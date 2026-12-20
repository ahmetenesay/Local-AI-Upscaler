using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;

namespace LocalAIUpscaler;

/// <summary>
/// Recursive folder/file scanning and exclusion helper for batch processing (Image, Video, Audio).
/// </summary>
public static class BatchDirectoryScanner
{
    public static string[] GetExtensionsForEngine(string engineType) => engineType switch
    {
        "Video" => new[] { ".mp4", ".mkv", ".avi", ".mov", ".webm", ".ts", ".m4v", ".flv", ".wmv" },
        "Audio" => new[] { ".mp3", ".ogg", ".opus", ".wav", ".flac", ".aac", ".m4a", ".wma", ".aiff", ".wv", ".ac3", ".dts", ".mp4", ".mkv", ".webm", ".avi", ".mov", ".m4v", ".ts" },
        _ => new[] { ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tiff", ".tif", ".tga" }
    };

    public static List<string> EnumerateSupportedFiles(
        string rootFolder,
        string engineType,
        IReadOnlySet<string>? excludedFiles = null,
        bool recursive = true)
    {
        if (string.IsNullOrWhiteSpace(rootFolder) || !Directory.Exists(rootFolder))
            return new List<string>();

        var extSet = new HashSet<string>(GetExtensionsForEngine(engineType), StringComparer.OrdinalIgnoreCase);
        var opts = new EnumerationOptions
        {
            RecurseSubdirectories = recursive,
            IgnoreInaccessible = true,
            AttributesToSkip = FileAttributes.System | FileAttributes.Hidden
        };

        var result = new List<string>();
        foreach (string file in Directory.EnumerateFiles(rootFolder, "*", opts))
        {
            if (!extSet.Contains(Path.GetExtension(file)))
                continue;
            if (excludedFiles != null && excludedFiles.Contains(file))
                continue;
            result.Add(file);
        }

        result.Sort(StringComparer.OrdinalIgnoreCase);
        return result;
    }
}

/// <summary>
/// Halloween-themed recursive directory/file tree window.
/// Users can select items to exclude from batch processing using checkboxes next to folders and files.
/// </summary>
public sealed class BatchTreeForm : Form
{
    private sealed class NodePayload
    {
        public string FullPath { get; init; } = string.Empty;
        public bool IsDirectory { get; init; }
        public int CheckState { get; set; } = 1; // 0 = Unchecked, 1 = Checked, 2 = Indeterminate
        public int MatchingFileCount { get; set; }
    }

    private readonly string _rootFolder;
    private readonly string _engineType;
    private readonly HashSet<string> _extSet;
    private readonly HashSet<string> _excludedFiles;

    private readonly HalloweenTreeView _treeView = new();
    private readonly Panel _treeViewport = new();
    private readonly HalloweenScrollBar _scrollBar = new();
    private readonly TextBox _searchBox = new();
    private readonly Label _summaryLabel = new();
    private readonly HalloweenCheckBox _skipExistingCheck = new();
    private readonly HalloweenButton _applyBtn = new();
    private readonly HalloweenButton _cancelBtn = new();

    private bool _updatingChecks;
    private bool _syncingScroll;
    private int _totalFileCount;

    public IReadOnlySet<string> ExcludedFiles => _excludedFiles;
    public int SelectedFileCount => Math.Max(0, _totalFileCount - _excludedFiles.Count);
    public int TotalFileCount => _totalFileCount;
    public bool SkipExistingSelected => _skipExistingCheck.Checked;

    public BatchTreeForm(string rootFolder, string engineType, IReadOnlySet<string>? existingExcludedFiles = null)
    {
        _rootFolder = rootFolder;
        _engineType = engineType;
        _extSet = new HashSet<string>(BatchDirectoryScanner.GetExtensionsForEngine(engineType), StringComparer.OrdinalIgnoreCase);
        _excludedFiles = existingExcludedFiles != null
            ? new HashSet<string>(existingExcludedFiles, StringComparer.OrdinalIgnoreCase)
            : new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        string modeTag = engineType switch
        {
            "Video" => "🎬 Video",
            "Audio" => "🎵 Ses",
            _ => "🖼️ Görsel"
        };

        Text = $"🎃 Toplu İşlem Dizin Ağacı — {modeTag}";
        Width = 760;
        Height = 680;
        MinimumSize = new Size(560, 480);
        StartPosition = FormStartPosition.CenterParent;
        BackColor = HalloweenTheme.BgDeep;
        ForeColor = HalloweenTheme.TextPrimary;
        Font = new Font("Segoe UI", 9.5f);
        Icon = HalloweenTheme.LoadEmbeddedIcon();
        ShowInTaskbar = false;

        BuildUi(modeTag);
        PopulateTree(filterText: null);
    }

    private void BuildUi(string modeTag)
    {
        var header = new Panel
        {
            Dock = DockStyle.Top,
            Height = 96,
            BackColor = HalloweenTheme.BgPanel,
            Padding = new Padding(16, 12, 16, 8)
        };
        header.Paint += (s, e) =>
        {
            using var pen = new Pen(HalloweenTheme.BorderDark, 1);
            e.Graphics.DrawLine(pen, 0, header.Height - 1, header.Width, header.Height - 1);
        };

        var titleLbl = new HalloweenLabel
        {
            Text = $"🌳 Dizin & Dosya Dışlama Ağacı ({modeTag})",
            Font = HalloweenTheme.GetFontHeaders(14f),
            ForeColor = HalloweenTheme.PumpkinLight,
            Location = new Point(16, 10),
            AutoSize = true
        };

        var pathLbl = new Label
        {
            Text = _rootFolder,
            Font = new Font("Segoe UI", 8.5f),
            ForeColor = HalloweenTheme.TextDim,
            Location = new Point(18, 36),
            Size = new Size(710, 18),
            AutoEllipsis = true,
            Anchor = AnchorStyles.Top | AnchorStyles.Left | AnchorStyles.Right
        };

        _searchBox.Location = new Point(18, 60);
        _searchBox.Size = new Size(340, 24);
        _searchBox.BackColor = HalloweenTheme.BgCard;
        _searchBox.ForeColor = HalloweenTheme.TextPrimary;
        _searchBox.BorderStyle = BorderStyle.FixedSingle;
        _searchBox.PlaceholderText = "🔍 Klasör veya dosya adı filtrele...";
        _searchBox.TextChanged += (s, e) => PopulateTree(_searchBox.Text.Trim());

        var btnSelectAll = CreateToolbarActionButton("☑ Tümünü Seç", 370, 58, 125, () => SetAllNodesChecked(true));
        var btnClearAll = CreateToolbarActionButton("☐ Tümünü Kaldır", 502, 58, 130, () => SetAllNodesChecked(false));
        var btnExpand = CreateToolbarActionButton("⊞ Genişlet", 640, 58, 96, () => _treeView.ExpandAll());

        header.Controls.Add(titleLbl);
        header.Controls.Add(pathLbl);
        header.Controls.Add(_searchBox);
        header.Controls.Add(btnSelectAll);
        header.Controls.Add(btnClearAll);
        header.Controls.Add(btnExpand);

        var footer = new Panel
        {
            Dock = DockStyle.Bottom,
            Height = 96,
            BackColor = HalloweenTheme.BgPanel,
            Padding = new Padding(16, 8, 16, 10)
        };
        footer.Paint += (s, e) =>
        {
            using var pen = new Pen(HalloweenTheme.BorderDark, 1);
            e.Graphics.DrawLine(pen, 0, 0, footer.Width, 0);
        };

        _skipExistingCheck.Text = "Eski dosyaların üstüne yazma (varsa atla)";
        _skipExistingCheck.Checked = AdvancedOptionsForm.SkipExistingFiles;
        _skipExistingCheck.Location = new Point(16, 10);
        _skipExistingCheck.Size = new Size(370, 26);
        _skipExistingCheck.Font = new Font("Segoe UI", 9f, FontStyle.Bold);

        _summaryLabel.Location = new Point(16, 48);
        _summaryLabel.Size = new Size(360, 24);
        _summaryLabel.Font = new Font("Segoe UI", 9.5f, FontStyle.Bold);
        _summaryLabel.ForeColor = HalloweenTheme.ZombieGreen;
        _summaryLabel.Anchor = AnchorStyles.Left | AnchorStyles.Bottom;

        _applyBtn.Text = "🎃 Seçimi Uygula";
        _applyBtn.Variant = HalloweenButtonVariant.Purple;
        _applyBtn.Font = HalloweenTheme.GetFontButtons(13.5f);
        _applyBtn.Size = new Size(195, 52);
        _applyBtn.Anchor = AnchorStyles.Right | AnchorStyles.Bottom;
        _applyBtn.Click += (s, e) =>
        {
            DialogResult = DialogResult.OK;
            Close();
        };

        _cancelBtn.Text = "İptal";
        _cancelBtn.Variant = HalloweenButtonVariant.Orange;
        _cancelBtn.Font = HalloweenTheme.GetFontButtons(13.5f);
        _cancelBtn.Size = new Size(115, 52);
        _cancelBtn.Anchor = AnchorStyles.Right | AnchorStyles.Bottom;
        _cancelBtn.Click += (s, e) =>
        {
            DialogResult = DialogResult.Cancel;
            Close();
        };

        footer.Resize += (s, e) =>
        {
            _applyBtn.Location = new Point(footer.Width - _applyBtn.Width - 16, 22);
            _cancelBtn.Location = new Point(_applyBtn.Left - _cancelBtn.Width - 10, 22);
            int maxLeftW = Math.Max(140, _cancelBtn.Left - 24);
            _skipExistingCheck.Width = maxLeftW;
            _summaryLabel.Width = maxLeftW;
        };

        footer.Controls.Add(_skipExistingCheck);
        footer.Controls.Add(_summaryLabel);
        footer.Controls.Add(_cancelBtn);
        footer.Controls.Add(_applyBtn);

        _treeView.BackColor = HalloweenTheme.BgCard;
        _treeView.ForeColor = HalloweenTheme.TextPrimary;
        _treeView.BorderStyle = BorderStyle.None;
        _treeView.ShowLines = true;
        _treeView.LineColor = HalloweenTheme.BorderDark;
        _treeView.FullRowSelect = true;
        _treeView.ItemHeight = 28;
        _treeView.Indent = 22;
        _treeView.CheckBoxes = false; // Draw custom Halloween red box + green check ourselves
        _treeView.DrawMode = TreeViewDrawMode.OwnerDrawAll;
        _treeView.DrawNode += DrawHalloweenTreeNode;
        _treeView.NodeMouseClick += HandleTreeNodeMouseClick;
        _treeView.KeyDown += HandleTreeKeyDown;
        _treeView.AfterExpand += (_, _) => SyncCustomScrollBarFromTree();
        _treeView.AfterCollapse += (_, _) => SyncCustomScrollBarFromTree();
        _treeView.ScrollStateChanged += (_, _) => SyncCustomScrollBarFromTree();

        _treeViewport.Dock = DockStyle.Fill;
        _treeViewport.BackColor = HalloweenTheme.BgCard;
        _treeViewport.Resize += (_, _) => LayoutClippedTree();
        _treeViewport.Controls.Add(_treeView);

        _scrollBar.Dock = DockStyle.Right;
        _scrollBar.Width = 10;
        _scrollBar.Visible = false;
        _scrollBar.ValueChanged += (_, _) =>
        {
            if (_syncingScroll || !_treeView.IsHandleCreated) return;
            _treeView.SetVerticalScrollPos(_scrollBar.Value);
        };

        var treeHost = new Panel
        {
            Dock = DockStyle.Fill,
            BackColor = HalloweenTheme.BgCard,
            Padding = new Padding(10, 8, 8, 8)
        };
        treeHost.Controls.Add(_treeViewport);
        treeHost.Controls.Add(_scrollBar);

        Controls.Add(treeHost);
        Controls.Add(footer);
        Controls.Add(header);
        LayoutClippedTree();
    }

    private Button CreateToolbarActionButton(string text, int x, int y, int width, Action onClick)
    {
        var btn = new Button
        {
            Text = text,
            Location = new Point(x, y),
            Size = new Size(width, 28),
            FlatStyle = FlatStyle.Flat,
            BackColor = HalloweenTheme.BgCard,
            ForeColor = HalloweenTheme.PumpkinLight,
            Font = new Font("Segoe UI", 8.5f, FontStyle.Bold),
            Cursor = Cursors.Hand
        };
        btn.FlatAppearance.BorderColor = HalloweenTheme.WitchPurpleDark;
        btn.FlatAppearance.BorderSize = 1;
        btn.FlatAppearance.MouseOverBackColor = HalloweenTheme.WitchPurpleDark;
        btn.Click += (_, _) => onClick();
        return btn;
    }

    private void PopulateTree(string? filterText)
    {
        _treeView.BeginUpdate();
        _treeView.Nodes.Clear();
        _totalFileCount = 0;

        if (Directory.Exists(_rootFolder))
        {
            var rootNode = BuildDirectoryNode(_rootFolder, filterText, isRoot: true);
            if (rootNode != null)
            {
                _treeView.Nodes.Add(rootNode);
                rootNode.Expand();
                // Auto-expand the first 2 levels so files are immediately visible
                foreach (TreeNode child in rootNode.Nodes)
                    child.Expand();
            }
        }

        // Accurately compute the true file total on initial load (remains accurate even when filter is active)
        _totalFileCount = BatchDirectoryScanner.EnumerateSupportedFiles(_rootFolder, _engineType, excludedFiles: null).Count;

        RecalculateParentStates(_treeView.Nodes);
        _treeView.EndUpdate();
        UpdateSummary();
        SyncCustomScrollBarFromTree();
    }

    private TreeNode? BuildDirectoryNode(string dirPath, string? filterText, bool isRoot = false)
    {
        var childNodes = new List<TreeNode>();
        int subFileCount = 0;

        try
        {
            foreach (string subDir in Directory.EnumerateDirectories(dirPath).OrderBy(p => p, StringComparer.OrdinalIgnoreCase))
            {
                var subNode = BuildDirectoryNode(subDir, filterText);
                if (subNode != null)
                {
                    childNodes.Add(subNode);
                    subFileCount += ((NodePayload)subNode.Tag!).MatchingFileCount;
                }
            }

            foreach (string file in Directory.EnumerateFiles(dirPath).OrderBy(p => p, StringComparer.OrdinalIgnoreCase))
            {
                if (!_extSet.Contains(Path.GetExtension(file)))
                    continue;

                string name = Path.GetFileName(file);
                if (!string.IsNullOrEmpty(filterText) &&
                    !name.Contains(filterText, StringComparison.OrdinalIgnoreCase) &&
                    !Path.GetFileName(dirPath).Contains(filterText, StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                bool isChecked = !_excludedFiles.Contains(file);
                var fNode = new TreeNode(name)
                {
                    Tag = new NodePayload
                    {
                        FullPath = file,
                        IsDirectory = false,
                        CheckState = isChecked ? 1 : 0,
                        MatchingFileCount = 1
                    }
                };
                childNodes.Add(fNode);
                subFileCount++;
            }
        }
        catch (Exception ex)
        {
            AppLogger.Debug("Dizin ağacı tarama atlandı ({0}): {1}", dirPath, ex.Message);
        }

        if (!isRoot && subFileCount == 0)
            return null;

        string dirName = isRoot ? Path.GetFileName(_rootFolder) : Path.GetFileName(dirPath);
        if (string.IsNullOrEmpty(dirName)) dirName = dirPath;

        var dirNode = new TreeNode($"{dirName}  ({subFileCount})")
        {
            Tag = new NodePayload
            {
                FullPath = dirPath,
                IsDirectory = true,
                CheckState = 1,
                MatchingFileCount = subFileCount
            }
        };
        dirNode.Nodes.AddRange(childNodes.ToArray());
        return dirNode;
    }

    private void RecalculateParentStates(TreeNodeCollection nodes)
    {
        foreach (TreeNode node in nodes)
        {
            if (node.Tag is NodePayload payload && payload.IsDirectory)
            {
                RecalculateParentStates(node.Nodes);
                if (node.Nodes.Count == 0)
                {
                    payload.CheckState = 0;
                    continue;
                }

                int checkedCount = 0;
                int indeterminateCount = 0;
                foreach (TreeNode child in node.Nodes)
                {
                    if (child.Tag is NodePayload cp)
                    {
                        if (cp.CheckState == 1) checkedCount++;
                        else if (cp.CheckState == 2) indeterminateCount++;
                    }
                }

                if (indeterminateCount > 0 || (checkedCount > 0 && checkedCount < node.Nodes.Count))
                    payload.CheckState = 2;
                else if (checkedCount == node.Nodes.Count)
                    payload.CheckState = 1;
                else
                    payload.CheckState = 0;
            }
        }
    }

    private void SetAllNodesChecked(bool check)
    {
        _updatingChecks = true;
        try
        {
            if (check)
            {
                _excludedFiles.Clear();
            }
            else
            {
                foreach (string f in BatchDirectoryScanner.EnumerateSupportedFiles(_rootFolder, _engineType))
                    _excludedFiles.Add(f);
            }

            ApplyCheckStateRecursive(_treeView.Nodes, check ? 1 : 0);
            _treeView.Invalidate();
            UpdateSummary();
        }
        finally
        {
            _updatingChecks = false;
        }
    }

    private void ToggleNodeCheck(TreeNode node)
    {
        if (_updatingChecks || node.Tag is not NodePayload payload)
            return;

        _updatingChecks = true;
        try
        {
            int newState = payload.CheckState == 1 ? 0 : 1;
            ApplyCheckStateToSubtree(node, newState);
            UpdateAncestorStates(node.Parent);
            _treeView.Invalidate();
            UpdateSummary();
        }
        finally
        {
            _updatingChecks = false;
        }
    }

    private void ApplyCheckStateRecursive(TreeNodeCollection nodes, int state)
    {
        foreach (TreeNode n in nodes)
            ApplyCheckStateToSubtree(n, state);
    }

    private void ApplyCheckStateToSubtree(TreeNode node, int state)
    {
        if (node.Tag is NodePayload payload)
        {
            payload.CheckState = state;
            if (!payload.IsDirectory)
            {
                if (state == 1) _excludedFiles.Remove(payload.FullPath);
                else _excludedFiles.Add(payload.FullPath);
            }
        }

        foreach (TreeNode child in node.Nodes)
            ApplyCheckStateToSubtree(child, state);
    }

    private static void UpdateAncestorStates(TreeNode? parent)
    {
        while (parent != null)
        {
            if (parent.Tag is NodePayload pp)
            {
                int checkedCount = 0;
                int indeterminateCount = 0;
                foreach (TreeNode child in parent.Nodes)
                {
                    if (child.Tag is NodePayload cp)
                    {
                        if (cp.CheckState == 1) checkedCount++;
                        else if (cp.CheckState == 2) indeterminateCount++;
                    }
                }

                if (indeterminateCount > 0 || (checkedCount > 0 && checkedCount < parent.Nodes.Count))
                    pp.CheckState = 2;
                else if (checkedCount == parent.Nodes.Count)
                    pp.CheckState = 1;
                else
                    pp.CheckState = 0;
            }
            parent = parent.Parent;
        }
    }

    private void UpdateSummary()
    {
        int selected = SelectedFileCount;
        int excluded = _excludedFiles.Count;
        _summaryLabel.ForeColor = selected > 0 ? HalloweenTheme.ZombieGreen : HalloweenTheme.BloodRedLight;
        _summaryLabel.Text = $"✔ Seçili: {selected} / {_totalFileCount} dosya   •   ✖ Dışlanan: {excluded}";
        _applyBtn.Enabled = selected > 0;
    }

    private void HandleTreeNodeMouseClick(object? sender, TreeNodeMouseClickEventArgs e)
    {
        if (e.Node == null) return;
        _treeView.SelectedNode = e.Node;

        int boxLeft = GetCheckboxLeft(e.Node);
        if (e.X >= boxLeft - 4 && e.X <= boxLeft + 24)
        {
            ToggleNodeCheck(e.Node);
        }
        else if (e.Button == MouseButtons.Left && e.Node.Tag is NodePayload p && !p.IsDirectory)
        {
            ToggleNodeCheck(e.Node);
        }
    }

    private void HandleTreeKeyDown(object? sender, KeyEventArgs e)
    {
        if (e.KeyCode == Keys.Space && _treeView.SelectedNode != null)
        {
            ToggleNodeCheck(_treeView.SelectedNode);
            e.Handled = true;
            e.SuppressKeyPress = true;
        }
    }

    private int GetCheckboxLeft(TreeNode node) => (node.Level * _treeView.Indent) + 22;

    private void DrawHalloweenTreeNode(object? sender, DrawTreeNodeEventArgs e)
    {
        if (e.Node == null || e.Bounds.Height <= 0) return;
        var g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;
        g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;

        bool selected = (e.State & TreeNodeStates.Selected) != 0;
        int visibleW = Math.Max(40, _treeViewport.ClientSize.Width);
        var rowRect = new Rectangle(0, e.Bounds.Top, visibleW, e.Bounds.Height);
        using (var bg = new SolidBrush(selected ? Color.FromArgb(46, 26, 68) : HalloweenTheme.BgCard))
            g.FillRectangle(bg, rowRect);

        if (selected)
        {
            using var selBar = new SolidBrush(HalloweenTheme.Pumpkin);
            g.FillRectangle(selBar, 0, e.Bounds.Top + 2, 3, e.Bounds.Height - 4);
        }

        int indentX = (e.Node.Level * _treeView.Indent) + 6;
        int cy = e.Bounds.Top + e.Bounds.Height / 2;

        // Folder expand/collapse triangle
        if (e.Node.Nodes.Count > 0)
        {
            Color triColor = e.Node.IsExpanded ? HalloweenTheme.Pumpkin : HalloweenTheme.PurpleViolin;
            using var triBrush = new SolidBrush(triColor);
            PointF[] pts = e.Node.IsExpanded
                ? new[] { new PointF(indentX + 1, cy - 3), new PointF(indentX + 11, cy - 3), new PointF(indentX + 6, cy + 4) }
                : new[] { new PointF(indentX + 3, cy - 5), new PointF(indentX + 3, cy + 5), new PointF(indentX + 10, cy) };
            g.FillPolygon(triBrush, pts);
        }

        // Sharp-cornered Halloween Checkbox (Red border + Green check)
        var payload = e.Node.Tag as NodePayload;
        int checkState = payload?.CheckState ?? 1;
        int boxX = indentX + 16;
        int boxSize = 16;
        var boxRect = new Rectangle(boxX, cy - boxSize / 2, boxSize, boxSize);

        using (var boxBg = new SolidBrush(checkState > 0 ? Color.FromArgb(42, 10, 16) : Color.FromArgb(18, 12, 20)))
            g.FillRectangle(boxBg, boxRect);
        using (var boxBorder = new Pen(checkState > 0 ? HalloweenTheme.BloodRedLight : HalloweenTheme.BloodRed, 1.6f))
            g.DrawRectangle(boxBorder, boxRect);

        if (checkState == 1)
        {
            using var checkPen = new Pen(HalloweenTheme.ZombieGreen, 2.2f)
            {
                StartCap = LineCap.Round,
                EndCap = LineCap.Round,
                LineJoin = LineJoin.Round
            };
            g.DrawLines(checkPen, new[]
            {
                new PointF(boxRect.Left + 3f, boxRect.Top + 8.5f),
                new PointF(boxRect.Left + 6.5f, boxRect.Top + 12f),
                new PointF(boxRect.Left + 13f, boxRect.Top + 4f)
            });
        }
        else if (checkState == 2)
        {
            using var midBr = new SolidBrush(HalloweenTheme.PumpkinLight);
            g.FillRectangle(midBr, boxRect.Left + 4, boxRect.Top + 4, boxSize - 8, boxSize - 8);
        }

        bool isDir = payload?.IsDirectory ?? false;
        string prefix = isDir ? "📁 " : (_engineType == "Audio" ? "🎵 " : _engineType == "Video" ? "🎬 " : "🖼️ ");
        Color textColor = checkState == 0
            ? HalloweenTheme.TextDim
            : (isDir ? HalloweenTheme.PumpkinLight : HalloweenTheme.TextPrimary);

        var textRect = new RectangleF(boxRect.Right + 8, e.Bounds.Top, Math.Max(40, visibleW - boxRect.Right - 14), e.Bounds.Height);
        if (isDir)
        {
            using var boldFont = new Font("Segoe UI", 9.5f, FontStyle.Bold);
            HalloweenTheme.DrawMixedText(g, prefix + e.Node.Text, boldFont, textColor, textRect, StringAlignment.Near, StringAlignment.Center);
        }
        else
        {
            HalloweenTheme.DrawMixedText(g, prefix + e.Node.Text, _treeView.Font, textColor, textRect, StringAlignment.Near, StringAlignment.Center);
        }
    }

    private void LayoutClippedTree()
    {
        if (_treeViewport.ClientSize.Width <= 0 || _treeViewport.ClientSize.Height <= 0)
            return;
        _treeView.Bounds = new Rectangle(
            0,
            0,
            _treeViewport.ClientSize.Width + SystemInformation.VerticalScrollBarWidth,
            _treeViewport.ClientSize.Height + SystemInformation.HorizontalScrollBarHeight);
        SyncCustomScrollBarFromTree();
    }

    private void SyncCustomScrollBarFromTree()
    {
        if (!_treeView.IsHandleCreated) return;
        if (_treeView.TryGetVerticalScrollInfo(out int min, out int max, out int page, out int pos))
        {
            _syncingScroll = true;
            try
            {
                bool scrollable = max >= page && max > min;
                _scrollBar.Visible = scrollable;
                if (scrollable)
                {
                    _scrollBar.Minimum = min;
                    _scrollBar.Maximum = max + 1;
                    _scrollBar.LargeChange = Math.Max(1, page);
                    _scrollBar.Value = pos;
                }
            }
            finally
            {
                _syncingScroll = false;
            }
        }
    }

    private sealed class HalloweenTreeView : TreeView
    {
        private const int SB_VERT = 1;
        private const int SIF_ALL = 0x17;
        private const int SIF_POS = 0x04;
        private const int WM_VSCROLL = 0x0115;
        private const int WM_MOUSEWHEEL = 0x020A;
        private const int WM_SIZE = 0x0005;
        private const int WM_KEYDOWN = 0x0100;
        private const int TVM_EXPAND = 0x1102;
        private const int SB_THUMBPOSITION = 4;

        public event EventHandler? ScrollStateChanged;

        [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
        private struct SCROLLINFO
        {
            public uint cbSize;
            public uint fMask;
            public int nMin;
            public int nMax;
            public uint nPage;
            public int nPos;
            public int nTrackPos;
        }

        [System.Runtime.InteropServices.DllImport("user32.dll")]
        private static extern bool GetScrollInfo(IntPtr hwnd, int nBar, ref SCROLLINFO lpsi);

        [System.Runtime.InteropServices.DllImport("user32.dll")]
        private static extern int SetScrollInfo(IntPtr hwnd, int nBar, ref SCROLLINFO lpsi, bool redraw);

        [System.Runtime.InteropServices.DllImport("user32.dll")]
        private static extern IntPtr SendMessage(IntPtr hWnd, int Msg, IntPtr wParam, IntPtr lParam);

        public bool TryGetVerticalScrollInfo(out int min, out int max, out int page, out int pos)
        {
            var si = new SCROLLINFO
            {
                cbSize = (uint)System.Runtime.InteropServices.Marshal.SizeOf<SCROLLINFO>(),
                fMask = SIF_ALL
            };
            if (GetScrollInfo(Handle, SB_VERT, ref si))
            {
                min = si.nMin;
                max = si.nMax;
                page = (int)si.nPage;
                pos = si.nPos;
                return true;
            }
            min = max = pos = 0;
            page = 1;
            return false;
        }

        public void SetVerticalScrollPos(int pos)
        {
            if (!IsHandleCreated) return;
            var si = new SCROLLINFO
            {
                cbSize = (uint)System.Runtime.InteropServices.Marshal.SizeOf<SCROLLINFO>(),
                fMask = SIF_POS,
                nPos = pos
            };
            SetScrollInfo(Handle, SB_VERT, ref si, false);
            SendMessage(Handle, WM_VSCROLL, (IntPtr)(SB_THUMBPOSITION | ((pos & 0xFFFF) << 16)), IntPtr.Zero);
        }

        protected override void WndProc(ref Message m)
        {
            base.WndProc(ref m);
            if (m.Msg is WM_VSCROLL or WM_MOUSEWHEEL or WM_SIZE or WM_KEYDOWN or TVM_EXPAND)
            {
                ScrollStateChanged?.Invoke(this, EventArgs.Empty);
            }
        }
    }
}
