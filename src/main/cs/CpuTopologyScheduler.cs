using System.Collections.Concurrent;
using System.Runtime.InteropServices;

namespace LocalAIUpscaler;

/// <summary>
/// Hardware topology-aware scheduler:
/// 1) Accurately detects hybrid (P+E, Core Ultra, etc.), homogeneous, and SMT/Non-HT layouts via GetLogicalProcessorInformationEx + GetSystemCpuSetInformation.
///    (combined with GetSystemCpuSetInformation).
/// 2) Provides two completely isolated workpools:
///    - GuiScheduler / GuiTaskFactory: UI helper pool pinned exclusively to E-Core CPU Sets.
///    - EngineScheduler / EngineTaskFactory: Full parallel conversion engine pool open to all physical P+E cores.
/// 3) Completely separates UI thread and conversion engine queues to prevent window freezes during GPU->CPU transitions.
/// </summary>
public static class CpuTopologyScheduler
{
    public sealed record CpuTopologyInfo(
        bool IsHybrid,
        bool IsSmtEnabled,
        int LogicalCoreCount,
        int PhysicalCoreCount,
        int PCoreLogicalCount,
        int ECoreLogicalCount,
        uint[] AllCpuSetIds,
        uint[] PCoreCpuSetIds,
        uint[] ECoreCpuSetIds)
    {
        public int OptimalSimdWorkers => Math.Max(1, PhysicalCoreCount);
    }

    private static readonly Lazy<CpuTopologyInfo> _topology = new(QueryTopology);
    private static readonly Lazy<TopologyAwareWorkpool> _guiPool = new(CreateGuiWorkpool);
    private static readonly Lazy<TopologyAwareWorkpool> _enginePool = new(CreateEngineWorkpool);

    public static CpuTopologyInfo Topology => _topology.Value;
    public static int OptimalSimdWorkers => Topology.OptimalSimdWorkers;

    public static TaskScheduler GuiScheduler => _guiPool.Value;
    public static TaskScheduler EngineScheduler => _enginePool.Value;

    public static TaskFactory GuiTaskFactory { get; } = new(
        CancellationToken.None,
        TaskCreationOptions.DenyChildAttach,
        TaskContinuationOptions.None,
        GuiScheduler);

    public static TaskFactory EngineTaskFactory { get; } = new(
        CancellationToken.None,
        TaskCreationOptions.DenyChildAttach,
        TaskContinuationOptions.None,
        EngineScheduler);

    public static ParallelOptions EngineParallelOptions => new()
    {
        MaxDegreeOfParallelism = OptimalSimdWorkers,
        TaskScheduler = EngineScheduler
    };

    public static Task RunOnGuiAsync(Action action, CancellationToken ct = default) =>
        Task.Factory.StartNew(() =>
        {
            PinCurrentThreadToECores();
            action();
        }, ct, TaskCreationOptions.DenyChildAttach, GuiScheduler);

    public static Task<T> RunOnGuiAsync<T>(Func<T> func, CancellationToken ct = default) =>
        Task.Factory.StartNew(() =>
        {
            PinCurrentThreadToECores();
            return func();
        }, ct, TaskCreationOptions.DenyChildAttach, GuiScheduler);

    public static Task RunOnEngineAsync(Action action, CancellationToken ct = default) =>
        Task.Factory.StartNew(() =>
        {
            AllowAllCoresForCurrentThread();
            action();
        }, ct, TaskCreationOptions.DenyChildAttach, EngineScheduler);

    public static Task<T> RunOnEngineAsync<T>(Func<T> func, CancellationToken ct = default) =>
        Task.Factory.StartNew(() =>
        {
            AllowAllCoresForCurrentThread();
            return func();
        }, ct, TaskCreationOptions.DenyChildAttach, EngineScheduler);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetSystemCpuSetInformation(
        IntPtr information,
        uint bufferLength,
        out uint returnedLength,
        IntPtr process,
        uint flags);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetLogicalProcessorInformationEx(
        int relationshipType,
        IntPtr buffer,
        ref uint returnedLength);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetThreadSelectedCpuSets(
        IntPtr thread,
        uint[]? cpuSetIds,
        uint cpuSetIdCount);

    [DllImport("kernel32.dll")]
    private static extern IntPtr GetCurrentThread();

    private static TopologyAwareWorkpool CreateGuiWorkpool()
    {
        var t = Topology;
        int workers = t.IsHybrid ? Math.Clamp(t.ECoreLogicalCount, 2, 4) : 2;
        return new TopologyAwareWorkpool("LocalAI-GUI", workers, ThreadPriority.Normal, pinToECores: true);
    }

    private static TopologyAwareWorkpool CreateEngineWorkpool()
    {
        var t = Topology;
        // Physical cores + 4 spare threads are reserved so orchestration (GPU feeder + prep + encode)
        // and SIMD row workers do not block each other.
        int workers = Math.Max(4, t.PhysicalCoreCount + 4);
        return new TopologyAwareWorkpool("LocalAI-Engine", workers, ThreadPriority.AboveNormal, pinToECores: false);
    }

    private static Dictionary<(ushort Group, byte LogicalIdx), (byte EffClass, int PhysicalId, bool Smt)> QueryHardwareCoreMap(out int physicalCoreCount, out bool hasAnySmt)
    {
        var map = new Dictionary<(ushort Group, byte LogicalIdx), (byte EffClass, int PhysicalId, bool Smt)>();
        physicalCoreCount = 0;
        hasAnySmt = false;

        try
        {
            uint len = 0;
            GetLogicalProcessorInformationEx(0, IntPtr.Zero, ref len); // RelationProcessorCore = 0
            if (len == 0) return map;

            IntPtr buf = Marshal.AllocHGlobal((int)len);
            try
            {
                if (!GetLogicalProcessorInformationEx(0, buf, ref len) || len == 0)
                    return map;

                int off = 0;
                int coreSeq = 0;
                while (off + 48 <= len)
                {
                    int rel = Marshal.ReadInt32(buf, off);
                    int size = Marshal.ReadInt32(buf, off + 4);
                    if (size <= 0 || off + size > len) break;

                    if (rel == 0)
                    {
                        byte flags = Marshal.ReadByte(buf, off + 8);
                        byte effClass = Marshal.ReadByte(buf, off + 9);
                        ushort groupCount = (ushort)Marshal.ReadInt16(buf, off + 30);
                        bool smt = (flags & 1) != 0;
                        if (smt) hasAnySmt = true;

                        for (int g = 0; g < groupCount; g++)
                        {
                            int maskOff = off + 32 + g * 16;
                            if (maskOff + 10 > off + size) break;
                            ulong mask = (ulong)Marshal.ReadInt64(buf, maskOff);
                            ushort group = (ushort)Marshal.ReadInt16(buf, maskOff + 8);

                            int bitCount = 0;
                            for (int b = 0; b < 64; b++)
                            {
                                if ((mask & (1UL << b)) != 0)
                                {
                                    bitCount++;
                                    map[(group, (byte)b)] = (effClass, coreSeq, smt);
                                }
                            }
                            if (bitCount > 1) hasAnySmt = true;
                        }
                        coreSeq++;
                    }
                    off += size;
                }
                physicalCoreCount = coreSeq;
            }
            finally
            {
                Marshal.FreeHGlobal(buf);
            }
        }
        catch (Exception ex)
        {
            AppLogger.Debug("GetLogicalProcessorInformationEx uyarısı: {0}", ex.Message);
        }

        return map;
    }

    private static CpuTopologyInfo QueryTopology()
    {
        try
        {
            var hwMap = QueryHardwareCoreMap(out int hwPhysCount, out bool hwSmt);

            GetSystemCpuSetInformation(IntPtr.Zero, 0, out uint needed, IntPtr.Zero, 0);
            if (needed == 0)
                return FallbackTopology();

            IntPtr buffer = Marshal.AllocHGlobal((int)needed);
            try
            {
                if (!GetSystemCpuSetInformation(buffer, needed, out uint returned, IntPtr.Zero, 0) || returned == 0)
                    return FallbackTopology();

                var allIds = new List<uint>();
                var entries = new List<(uint Id, ushort Group, int PhysicalKey, byte EffClass)>();
                var physicalCores = new HashSet<(ushort Group, int CoreKey)>();

                int offset = 0;
                while (offset + 8 <= returned)
                {
                    uint size = (uint)Marshal.ReadInt32(buffer, offset);
                    int type = Marshal.ReadInt32(buffer, offset + 4);
                    if (size == 0 || offset + size > returned)
                        break;

                    if (type == 0 && size >= 24)
                    {
                        uint id = (uint)Marshal.ReadInt32(buffer, offset + 8);
                        ushort group = (ushort)Marshal.ReadInt16(buffer, offset + 12);
                        byte logicalIdx = Marshal.ReadByte(buffer, offset + 14);
                        byte coreIndex = Marshal.ReadByte(buffer, offset + 15);
                        byte cpuSetEff = Marshal.ReadByte(buffer, offset + 19);

                        byte effClass = hwMap.TryGetValue((group, logicalIdx), out var hwInfo)
                            ? hwInfo.EffClass
                            : cpuSetEff;
                        int physKey = hwMap.TryGetValue((group, logicalIdx), out var hwInfo2)
                            ? hwInfo2.PhysicalId
                            : coreIndex;

                        allIds.Add(id);
                        entries.Add((id, group, physKey, effClass));
                        physicalCores.Add((group, physKey));
                    }

                    offset += (int)size;
                }

                if (entries.Count == 0)
                    return FallbackTopology();

                byte minEff = entries.Min(e => e.EffClass);
                byte maxEff = entries.Max(e => e.EffClass);
                bool isHybrid = maxEff > minEff;

                uint[] eIds = isHybrid
                    ? entries.Where(e => e.EffClass == minEff).Select(e => e.Id).ToArray()
                    : Array.Empty<uint>();
                uint[] pIds = isHybrid
                    ? entries.Where(e => e.EffClass > minEff).Select(e => e.Id).ToArray()
                    : allIds.ToArray();

                int physCount = hwPhysCount > 0 ? hwPhysCount : Math.Max(1, physicalCores.Count);
                bool isSmt = hwSmt || entries.Count > physCount;

                return new CpuTopologyInfo(
                    IsHybrid: isHybrid,
                    IsSmtEnabled: isSmt,
                    LogicalCoreCount: entries.Count,
                    PhysicalCoreCount: physCount,
                    PCoreLogicalCount: pIds.Length,
                    ECoreLogicalCount: eIds.Length,
                    AllCpuSetIds: allIds.ToArray(),
                    PCoreCpuSetIds: pIds,
                    ECoreCpuSetIds: eIds);
            }
            finally
            {
                Marshal.FreeHGlobal(buffer);
            }
        }
        catch (Exception ex)
        {
            AppLogger.Debug("CPU Sets topoloji sorgusu başarısız: {0}", ex.Message);
            return FallbackTopology();
        }
    }

    private static CpuTopologyInfo FallbackTopology()
    {
        int count = Math.Max(1, Environment.ProcessorCount);
        return new CpuTopologyInfo(
            IsHybrid: false,
            IsSmtEnabled: false,
            LogicalCoreCount: count,
            PhysicalCoreCount: count,
            PCoreLogicalCount: count,
            ECoreLogicalCount: 0,
            AllCpuSetIds: Array.Empty<uint>(),
            PCoreCpuSetIds: Array.Empty<uint>(),
            ECoreCpuSetIds: Array.Empty<uint>());
    }

    public static void PinCurrentThreadToECores()
    {
        var topo = Topology;
        if (!topo.IsHybrid || topo.ECoreCpuSetIds.Length == 0)
            return;

        try
        {
            SetThreadSelectedCpuSets(GetCurrentThread(), topo.ECoreCpuSetIds, (uint)topo.ECoreCpuSetIds.Length);
        }
        catch { }
    }

    public static void AllowAllCoresForCurrentThread()
    {
        var topo = Topology;
        if (topo.AllCpuSetIds.Length == 0)
            return;

        try
        {
            SetThreadSelectedCpuSets(GetCurrentThread(), topo.AllCpuSetIds, (uint)topo.AllCpuSetIds.Length);
        }
        catch { }
    }

    public static void LogTopology()
    {
        var t = Topology;
        _ = _guiPool.Value;
        _ = _enginePool.Value;
        AppLogger.Info(
            "CPU Topolojisi: {0} | {1} | Fiziksel={2}, Mantıksal={3} (P={4}, E={5}) | SIMD={6} | İş Havuzları: GUI={7} (E-Core), Motor={8} (P+E)",
            t.IsHybrid ? "Hibrit (P+E)" : "Homojen",
            t.IsSmtEnabled ? "SMT/HT Açık" : "Non-HT",
            t.PhysicalCoreCount,
            t.LogicalCoreCount,
            t.PCoreLogicalCount,
            t.ECoreLogicalCount,
            SimdPixelKernels.ActiveIsaName,
            _guiPool.Value.MaximumConcurrencyLevel,
            _enginePool.Value.MaximumConcurrencyLevel);
    }

    private sealed class TopologyAwareWorkpool : TaskScheduler, IDisposable
    {
        [ThreadStatic]
        private static TopologyAwareWorkpool? t_currentPool;

        private readonly BlockingCollection<Task> _queue = new();
        private readonly Thread[] _threads;
        private readonly int _maxConcurrency;

        public override int MaximumConcurrencyLevel => _maxConcurrency;

        public TopologyAwareWorkpool(string prefix, int workerCount, ThreadPriority priority, bool pinToECores)
        {
            _maxConcurrency = Math.Max(1, workerCount);
            _threads = new Thread[_maxConcurrency];

            for (int i = 0; i < _maxConcurrency; i++)
            {
                var thread = new Thread(() =>
                {
                    t_currentPool = this;
                    if (pinToECores)
                        PinCurrentThreadToECores();
                    else
                        AllowAllCoresForCurrentThread();

                    try
                    {
                        foreach (var task in _queue.GetConsumingEnumerable())
                            TryExecuteTask(task);
                    }
                    catch (ObjectDisposedException) { }
                    catch (InvalidOperationException) { }
                })
                {
                    IsBackground = true,
                    Priority = priority,
                    Name = $"{prefix}-{i}"
                };
                _threads[i] = thread;
                thread.Start();
            }
        }

        protected override IEnumerable<Task> GetScheduledTasks() => _queue.ToArray();

        protected override void QueueTask(Task task)
        {
            if (!_queue.IsAddingCompleted)
                _queue.Add(task);
        }

        protected override bool TryExecuteTaskInline(Task task, bool taskWasPreviouslyQueued)
        {
            if (t_currentPool != this || taskWasPreviouslyQueued)
                return false;
            return TryExecuteTask(task);
        }

        public void Dispose()
        {
            _queue.CompleteAdding();
        }
    }
}
