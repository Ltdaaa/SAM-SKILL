using System.Globalization;
using System.Text.Json;
using DocumentFormat.OpenXml;
using DocumentFormat.OpenXml.Packaging;
using DocumentFormat.OpenXml.Wordprocessing;
using A = DocumentFormat.OpenXml.Drawing;
using DW = DocumentFormat.OpenXml.Drawing.Wordprocessing;
using PIC = DocumentFormat.OpenXml.Drawing.Pictures;
using WpPageSize = DocumentFormat.OpenXml.Wordprocessing.PageSize;

var repoRoot = ResolveRepoRoot(args);
var outputsRoot = Path.Combine(repoRoot, "outputs");
var reportAssetsDir = Path.Combine(outputsRoot, "report_assets_2026-06-14");
var reportDigestPath = Path.Combine(reportAssetsDir, "report_digest.json");
var fullBatchSummaryPath = Path.Combine(outputsRoot, "qwen_kvasir_voc_500_2026-06-12", "all_datasets_summary.json");
var trainLogPath = Path.Combine(outputsRoot, "qwen_two_round_manual_train_logs_2026-06-13_e3_resumable", "train_full.stdout.log");
var outputDocxPath = Path.Combine(repoRoot, "docs", "reports", "2026-06-14-qwen-two-round-detailed-report-revised.docx");

Directory.CreateDirectory(Path.GetDirectoryName(outputDocxPath)!);

var digest = LoadReportDigest(reportDigestPath);
var fullBatch = LoadFullBatchSummary(fullBatchSummaryPath);
var lastTrainState = ReadLastTrainState(trainLogPath);

CreateReport(outputDocxPath, reportAssetsDir, digest, fullBatch, lastTrainState);
Console.WriteLine(outputDocxPath);

static void CreateReport(
    string outputDocxPath,
    string reportAssetsDir,
    ReportDigest digest,
    FullBatchSummary fullBatch,
    TrainState? lastTrainState)
{
    using var doc = WordprocessingDocument.Create(outputDocxPath, WordprocessingDocumentType.Document);
    var mainPart = doc.AddMainDocumentPart();
    mainPart.Document = new Document(new Body());

    AddStyles(mainPart);

    var body = mainPart.Document.Body ?? throw new InvalidOperationException("Document body is missing.");
    uint imageId = 1;

    body.Append(
        CreateParagraph("Qwen 两轮调度器阶段性详细汇报", "Title"),
        CreateParagraph("版本日期：2026-06-14", "Subtitle"),
        CreateParagraph("本报告围绕当前两轮调度实验给出三类信息：方法全流程逻辑、训练前后数值差异、以及样本级可视化对比。报告中的直接对比结论，均来自同一批 30 张 Kvasir 样本。", "BodyText")
    );

    AddSection(body, "1. 报告范围与核心结论");
    body.Append(
        CreateParagraph("本次汇报包含两层证据。第一层是 30 张 Kvasir 同样本对比实验，用于直接比较 Qwen 零样本调度与加载 LoRA 适配器后的两轮调度效果。第二层是此前的 Kvasir 500 与 VOC 500 大批量背景评测，用于说明系统从早期单动作基线向两轮调度框架演进的整体位置。", "BodyText"),
        CreateParagraph("在可直接比较的 30 张 Kvasir 样本上，训练后版本同时提升了 Round-1 IoU、Round-2 IoU 和 improved rate。这说明当前适配器训练是有效的，调度器已经开始学到更合理的第二轮修正行为。", "BodyText"),
        CreateParagraph("同时也要保持判断克制：训练后版本的 mean_round2_iou 仍低于其自身的 mean_round1_iou。也就是说，第二轮已经有增益，但还没有稳定到“第二轮基本只修正、不破坏”的成熟状态。", "BodyText")
    );

    AddSection(body, "2. 全流程逻辑与模块衔接");
    body.Append(
        CreateParagraph("这套系统的目标不是把 CLIP、DINO 和 SAM 机械拼接，而是把“文本驱动的交互式分割”拆成一条清楚的数据链。前端负责文本与图像区域对齐，中段负责 prompt 动作调度，后端负责利用 SAM 输出构建反馈，并最终沉淀为轨迹数据。", "BodyText"),
        CreateParagraph("具体流程如下：文本指令与图像共同进入对齐模块，生成 focus map 与第一轮统计特征；第一轮调度器据此选择 point、box 或 point+box；SAM 生成 round1 mask 后，系统继续抽取 mask 面积、连通域数量、focus 内外分布等反馈特征；第二轮调度器再决定是补正点、补负点，还是保持当前结果；最后输出最终 mask，并把全过程记录成一条完整轨迹。", "BodyText")
    );
    AddImage(mainPart, body, Path.Combine(reportAssetsDir, "pipeline_flow.png"), 6.8, ref imageId, "Two-round Qwen scheduling pipeline");
    body.Append(CreateParagraph("图 1 展示了从图像与文本输入，到 focus map、第一轮动作、SAM 初分割、反馈分析、第二轮修正，再到轨迹记录的完整数据流。", "Caption"));

    AddSection(body, "3. 数据流传递与轨迹字段");
    AddSimpleTable(
        body,
        new[] { "阶段", "输入", "核心处理", "输出", "传递给下一步" },
        new[]
        {
            new[] { "文本对齐定位", "图像 + 文本指令", "CLIP 文本语义与 DINO dense 特征对齐，生成 focus map", "focus map + Round-1 特征", "Round-1 调度器" },
            new[] { "Round-1 调度", "focus map 特征 + 文本语义", "选择 point / box / point+box", "第一轮 prompt", "SAM 分割器" },
            new[] { "SAM 初分割", "图像 + 第一轮 prompt", "输出初始 mask", "round1 mask", "反馈特征抽取器" },
            new[] { "反馈分析", "focus map + round1 mask", "分析缺失、过分割、focus 内外质量", "Round-2 特征", "Round-2 调度器" },
            new[] { "Round-2 修正", "Round-2 特征", "选择 add_pos_point / add_neg_point / 保持", "第二轮 prompt", "SAM 再分割" },
            new[] { "轨迹沉淀", "两轮动作 + mask + IoU", "记录动作、结果与最终结局", "trajectory sample", "后续训练 / 分析" }
        });
    body.Append(
        CreateParagraph("从轨迹数据构建角度看，一条样本记录至少应保存：样本 ID、文本指令、Round-1 动作、Round-2 动作、每轮 prompt 参数、每轮 mask、每轮 IoU、delta IoU，以及最终是否改进。这样后续无论是做规则提炼、做 Qwen 调度训练，还是做错误统计，都可以直接基于轨迹数据完成，而不必重复跑整套 SAM。", "BodyText")
    );

    AddSection(body, "4. 当前训练与评测设置");
    var trainStateText = lastTrainState is null
        ? "训练日志未解析到有效 JSON 行。"
        : $"当前可用适配器对应日志可追踪到 epoch {lastTrainState.Epoch}、step {lastTrainState.Step}，最后可见 loss 为 {lastTrainState.Loss.ToString("F4", CultureInfo.InvariantCulture)}。训练过程中虽出现过恢复文件损坏，但导出的 adapter 权重本身是可用的，并已完成评测。";
    body.Append(
        CreateParagraph(trainStateText, "BodyText"),
        CreateParagraph("本次直接数值对比严格限定在同一批 30 张 Kvasir 样本上进行，保证零样本版本与训练版本的输入、样本集合和可视化样本完全一致。因此，这组结果可以直接解释为“调度器训练前后”的真实差异。", "BodyText"),
        CreateParagraph("另有一组更大规模的历史背景结果来自 2026-06-12 的 Kvasir 500 与 VOC 500 批量评测。这组结果用于说明系统早期整体水平，但由于调度器版本、评测任务和策略阶段不同，不应与当前 30 张同样本实验做严格横向比较。", "BodyText")
    );
    AddImage(mainPart, body, Path.Combine(reportAssetsDir, "training_loss_curve.png"), 6.2, ref imageId, "Training loss curve");
    body.Append(CreateParagraph("图 2 为当前可用训练日志对应的损失曲线。", "Caption"));

    AddSection(body, "5. 30 张 Kvasir 同样本直接对比");
    AddSimpleTable(
        body,
        new[] { "指标", "Qwen 零样本", "Qwen + LoRA 适配器", "绝对差值" },
        new[]
        {
            new[]
            {
                "mean_round1_iou",
                FormatMetric(digest.ZeroSummary.MeanRound1Iou),
                FormatMetric(digest.AdapterSummary.MeanRound1Iou),
                SignedMetric(digest.DeltaRound1Iou)
            },
            new[]
            {
                "mean_round2_iou",
                FormatMetric(digest.ZeroSummary.MeanRound2Iou),
                FormatMetric(digest.AdapterSummary.MeanRound2Iou),
                SignedMetric(digest.DeltaRound2Iou)
            },
            new[]
            {
                "improved_rate",
                FormatPercent(digest.ZeroSummary.ImprovedRate),
                FormatPercent(digest.AdapterSummary.ImprovedRate),
                SignedPercent(digest.DeltaImprovedRate)
            }
        });
    body.Append(
        CreateParagraph($"训练后版本的 Round-1 IoU 从 {FormatMetric(digest.ZeroSummary.MeanRound1Iou)} 提升到 {FormatMetric(digest.AdapterSummary.MeanRound1Iou)}，绝对提升 {SignedMetric(digest.DeltaRound1Iou)}。", "BodyText"),
        CreateParagraph($"训练后版本的 Round-2 IoU 从 {FormatMetric(digest.ZeroSummary.MeanRound2Iou)} 提升到 {FormatMetric(digest.AdapterSummary.MeanRound2Iou)}，绝对提升 {SignedMetric(digest.DeltaRound2Iou)}。", "BodyText"),
        CreateParagraph($"第二轮真正产生正向修正的样本比例，从 {FormatPercent(digest.ZeroSummary.ImprovedRate)} 提升到 {FormatPercent(digest.AdapterSummary.ImprovedRate)}，提升了 {SignedPercent(digest.DeltaImprovedRate)}。这说明训练后的第二轮不再只是固定追加，而开始具备基于反馈做针对性修正的能力。", "BodyText"),
        CreateParagraph($"需要注意的是，训练后版本虽然取得了更好的 mean_round2_iou，但其 mean_round2_iou={FormatMetric(digest.AdapterSummary.MeanRound2Iou)} 仍低于 mean_round1_iou={FormatMetric(digest.AdapterSummary.MeanRound1Iou)}。这意味着当前第二轮策略还处在“有效但未稳定”的阶段。", "BodyText")
    );
    AddImage(mainPart, body, Path.Combine(reportAssetsDir, "metric_comparison.png"), 6.0, ref imageId, "Quantitative comparison");
    body.Append(CreateParagraph("图 3 展示了训练前后在同样本上的核心指标对比。", "Caption"));

    AddSection(body, "6. 动作分布与调度行为差异");
    AddSimpleTable(
        body,
        new[] { "阶段", "零样本版本", "训练后版本", "解释" },
        new[]
        {
            new[]
            {
                "Round-1",
                $"point_box={digest.ZeroSummary.Round1ActionCounts.GetValueOrDefault("point_box")}，point={digest.ZeroSummary.Round1ActionCounts.GetValueOrDefault("point")}",
                $"point_box={digest.AdapterSummary.Round1ActionCounts.GetValueOrDefault("point_box")}，point={digest.AdapterSummary.Round1ActionCounts.GetValueOrDefault("point")}",
                "第一轮动作分布变化不大，说明训练收益主要来自后续修正阶段，而不是彻底改写首轮选择。"
            },
            new[]
            {
                "Round-2",
                $"add_pos_point={digest.ZeroSummary.Round2ActionCounts.GetValueOrDefault("add_pos_point")}",
                $"add_pos_point={digest.AdapterSummary.Round2ActionCounts.GetValueOrDefault("add_pos_point")}，add_neg_point={digest.AdapterSummary.Round2ActionCounts.GetValueOrDefault("add_neg_point")}",
                "训练后版本不再只会补正点，而开始在部分样本上使用负点抑制过分割。"
            }
        });
    body.Append(
        CreateParagraph("从动作层面看，最关键的变化是：零样本版本的第二轮始终只会选择 add_pos_point，而训练后版本已经能够在 8 个样本上使用 add_neg_point。这说明调度器开始区分“需要补全”和“需要抑制”两种不同反馈，而不再把所有问题都当成同一类缺失问题处理。", "BodyText")
    );
    AddImage(mainPart, body, Path.Combine(reportAssetsDir, "action_distribution.png"), 6.0, ref imageId, "Action distribution");
    body.Append(CreateParagraph("图 4 展示了训练前后两轮动作分布差异。", "Caption"));

    AddSection(body, "7. 样本级差距与误差分析");
    body.Append(
        CreateParagraph("从样本级别看，训练带来的收益并不是平均分布的，而是集中体现在一部分原本存在过分割、定位偏差或二轮修正方向错误的样本上。换句话说，当前训练已经有效，但还没有把第二轮策略优化到一个全局稳定的阶段。", "BodyText")
    );
    AddImage(mainPart, body, Path.Combine(reportAssetsDir, "sample_delta.png"), 6.0, ref imageId, "Sample-level delta");
    body.Append(CreateParagraph("图 5 给出了样本级别的 delta IoU 分布。", "Caption"));
    AddSimpleTable(
        body,
        new[] { "Top 改进样本", "delta IoU", "Top 退化样本", "delta IoU" },
        BuildTopChangeRows(digest));
    body.Append(
        CreateParagraph("其中最典型的正向样本 cju13cgqmnhwn0988yrainhcp 带来了显著增益，说明在部分复杂样本上，训练后的第二轮已经能够纠正零样本版本的修正方向。与此同时，也仍有少量样本出现退化，说明当前第二轮策略在某些边界模糊、面积异常或第一轮已经较好的样本上，仍可能出现“继续修正反而变差”的问题。", "BodyText")
    );

    AddSection(body, "8. 定性可视化对比");
    body.Append(
        CreateParagraph("为了避免仅由均值判断，本报告另外抽取了 4 个共享样本进行定性对照。阅读这些可视化时，建议重点观察三点：第一轮是否已接近目标区域，第二轮是在补全缺失还是抑制溢出，以及训练后版本是否减少了机械性扩大 mask 的现象。", "BodyText")
    );
    AddImage(mainPart, body, Path.Combine(reportAssetsDir, "qualitative_preview_sheet.png"), 6.8, ref imageId, "Qualitative comparison");
    body.Append(CreateParagraph("图 6 为 4 个共享样本的零样本 / 训练后定性对照。", "Caption"));

    AddSection(body, "9. 历史全量背景结果（非本次直接对照）");
    AddSimpleTable(
        body,
        new[] { "数据集", "样本数", "manager_iou", "oracle_iou", "match_rate", "mask_area_ratio", "gt_area_ratio" },
        new[]
        {
            new[]
            {
                "Kvasir",
                fullBatch.Datasets["kvasir"].SampleCount.ToString(CultureInfo.InvariantCulture),
                FormatMetric(fullBatch.Datasets["kvasir"].MeanManagerIou),
                FormatMetric(fullBatch.Datasets["kvasir"].MeanOracleIou),
                FormatPercent(fullBatch.Datasets["kvasir"].ManagerOracleMatchRate),
                FormatMetric(fullBatch.Datasets["kvasir"].MeanMaskAreaRatio),
                FormatMetric(fullBatch.Datasets["kvasir"].MeanGtAreaRatio)
            },
            new[]
            {
                "VOC",
                fullBatch.Datasets["voc"].SampleCount.ToString(CultureInfo.InvariantCulture),
                FormatMetric(fullBatch.Datasets["voc"].MeanManagerIou),
                FormatMetric(fullBatch.Datasets["voc"].MeanOracleIou),
                FormatPercent(fullBatch.Datasets["voc"].ManagerOracleMatchRate),
                FormatMetric(fullBatch.Datasets["voc"].MeanMaskAreaRatio),
                FormatMetric(fullBatch.Datasets["voc"].MeanGtAreaRatio)
            },
            new[]
            {
                "Overall",
                fullBatch.Overall.SampleCount.ToString(CultureInfo.InvariantCulture),
                FormatMetric(fullBatch.Overall.MeanManagerIou),
                FormatMetric(fullBatch.Overall.MeanOracleIou),
                FormatPercent(fullBatch.Overall.ManagerOracleMatchRate),
                FormatMetric(fullBatch.Overall.MeanMaskAreaRatio),
                FormatMetric(fullBatch.Overall.MeanGtAreaRatio)
            }
        });
    body.Append(
        CreateParagraph("这组历史全量结果说明，系统早期确实存在“动作单一、点提示偏置明显、与 oracle 仍有较大差距”的问题。当前的两轮 Qwen 调度与轨迹数据路线，本质上就是在解决这个问题：让系统从单动作、弱反馈，逐步转向多动作、带反馈、可记录、可继续训练的交互式调度框架。", "BodyText")
    );

    AddSection(body, "10. 综合判断与下一步建议");
    body.Append(
        CreateParagraph("综合来看，当前技术路线与最初设想是对齐的。它并不是简单地把 CLIP、DINO 和 SAM 堆叠起来，而是把文本对齐、prompt 调度、SAM 反馈和轨迹沉淀组织成一条可解释、可训练、可扩展的数据链。", "BodyText"),
        CreateParagraph("现阶段最重要的三点结论是：第一，训练后的两轮调度器已经优于零样本版本；第二，负点抑制能力已经开始出现，说明第二轮动作空间开始被真正利用；第三，轨迹数据路线是成立的，因为每一轮动作、反馈特征与最终结局都已经可以被结构化记录。", "BodyText"),
        CreateParagraph("下一步建议按优先级推进：1）继续扩展轨迹数据，并明确区分漏分割、过分割和定位偏移三类错误；2）在保持当前流程不变的前提下，扩大同样本评测规模；3）再基于轨迹数据对 Qwen 调度器做更稳定的 SFT，重点提升“第二轮尽量不破坏已正确样本”的能力。", "BodyText")
    );

    body.Append(
        new SectionProperties(
            new WpPageSize { Width = 11906U, Height = 16838U },
            new PageMargin
            {
                Top = 1440,
                Right = 1440U,
                Bottom = 1440,
                Left = 1440U,
                Header = 720U,
                Footer = 720U,
                Gutter = 0U
            }
        )
    );

    mainPart.Document.Save();
}

static void AddStyles(MainDocumentPart mainPart)
{
    var stylePart = mainPart.AddNewPart<StyleDefinitionsPart>();
    stylePart.Styles = new Styles(
        new DocDefaults(
            new RunPropertiesDefault(
                new RunPropertiesBaseStyle(
                    new RunFonts
                    {
                        Ascii = "Calibri",
                        HighAnsi = "Calibri",
                        EastAsia = "Microsoft YaHei",
                        ComplexScript = "Calibri"
                    },
                    new FontSize { Val = "22" },
                    new FontSizeComplexScript { Val = "22" },
                    new Color { Val = "222222" }
                )
            ),
            new ParagraphPropertiesDefault(
                new ParagraphPropertiesBaseStyle(
                    new SpacingBetweenLines
                    {
                        Line = "300",
                        LineRule = LineSpacingRuleValues.Auto,
                        After = "120"
                    }
                )
            )
        ),
        CreateStyle("Title", "Title", "40", true, "1F3864", JustificationValues.Center, "0", "220", false),
        CreateStyle("Subtitle", "Subtitle", "20", false, "666666", JustificationValues.Center, "0", "180", false),
        CreateStyle("Heading1", "Heading 1", "28", true, "1F3864", null, "220", "80", true, 0),
        CreateStyle("BodyText", "Body Text", "22", false, "222222", null, "0", "120", false),
        CreateStyle("Caption", "Caption", "18", false, "666666", JustificationValues.Center, "40", "120", false)
    );
    stylePart.Styles.Save();
}

static Style CreateStyle(
    string styleId,
    string styleName,
    string fontSize,
    bool bold,
    string color,
    JustificationValues? justification,
    string before,
    string after,
    bool primary,
    int? outlineLevel = null)
{
    var runProps = new StyleRunProperties(
        new RunFonts
        {
            Ascii = "Calibri",
            HighAnsi = "Calibri",
            EastAsia = "Microsoft YaHei",
            ComplexScript = "Calibri"
        },
        new FontSize { Val = fontSize },
        new FontSizeComplexScript { Val = fontSize },
        new Color { Val = color }
    );

    if (bold)
    {
        runProps.Append(new Bold());
    }

    var paraProps = new StyleParagraphProperties(
        new SpacingBetweenLines
        {
            Before = before,
            After = after,
            Line = "300",
            LineRule = LineSpacingRuleValues.Auto
        }
    );

    if (justification.HasValue)
    {
        paraProps.Append(new Justification { Val = justification.Value });
    }

    if (outlineLevel.HasValue)
    {
        paraProps.Append(new OutlineLevel { Val = outlineLevel.Value });
    }

    var style = new Style(
        new StyleName { Val = styleName },
        new BasedOn { Val = "Normal" },
        new NextParagraphStyle { Val = "Normal" },
        new UIPriority { Val = 1 },
        paraProps,
        runProps)
    {
        Type = StyleValues.Paragraph,
        StyleId = styleId,
        CustomStyle = true
    };

    if (primary)
    {
        style.Append(new PrimaryStyle());
    }

    return style;
}

static void AddSection(Body body, string title)
{
    body.Append(CreateParagraph(title, "Heading1"));
}

static Paragraph CreateParagraph(string text, string styleId)
{
    return new Paragraph(
        new ParagraphProperties(new ParagraphStyleId { Val = styleId }),
        new Run(new Text(text) { Space = SpaceProcessingModeValues.Preserve })
    );
}

static void AddSimpleTable(Body body, string[] headers, string[][] rows)
{
    var table = new Table(
        new TableProperties(
            new TableWidth { Width = "5000", Type = TableWidthUnitValues.Pct },
            new TableBorders(
                new TopBorder { Val = BorderValues.Single, Size = 8, Color = "7F7F7F" },
                new LeftBorder { Val = BorderValues.Single, Size = 8, Color = "BFBFBF" },
                new BottomBorder { Val = BorderValues.Single, Size = 8, Color = "7F7F7F" },
                new RightBorder { Val = BorderValues.Single, Size = 8, Color = "BFBFBF" },
                new InsideHorizontalBorder { Val = BorderValues.Single, Size = 4, Color = "D9D9D9" },
                new InsideVerticalBorder { Val = BorderValues.Single, Size = 4, Color = "D9D9D9" }
            ),
            new TableCellMarginDefault(
                new TopMargin { Width = "60", Type = TableWidthUnitValues.Dxa },
                new StartMargin { Width = "90", Type = TableWidthUnitValues.Dxa },
                new BottomMargin { Width = "60", Type = TableWidthUnitValues.Dxa },
                new EndMargin { Width = "90", Type = TableWidthUnitValues.Dxa }
            )
        )
    );

    var grid = new TableGrid();
    var width = 9360 / headers.Length;
    foreach (var _ in headers)
    {
        grid.Append(new GridColumn { Width = width.ToString(CultureInfo.InvariantCulture) });
    }
    table.Append(grid);

    var headerRow = new TableRow();
    foreach (var header in headers)
    {
        headerRow.Append(CreateCell(header, true, "D9E2F3"));
    }
    table.Append(headerRow);

    for (var i = 0; i < rows.Length; i++)
    {
        var row = new TableRow();
        foreach (var value in rows[i])
        {
            row.Append(CreateCell(value, false, i % 2 == 0 ? null : "F7F7F7"));
        }
        table.Append(row);
    }

    body.Append(table);
    body.Append(new Paragraph());
}

static TableCell CreateCell(string text, bool bold, string? fill)
{
    var props = new TableCellProperties(new TableCellWidth { Width = "0", Type = TableWidthUnitValues.Auto });
    if (!string.IsNullOrWhiteSpace(fill))
    {
        props.Append(new Shading
        {
            Val = ShadingPatternValues.Clear,
            Color = "auto",
            Fill = fill
        });
    }

    var runProps = new RunProperties();
    if (bold)
    {
        runProps.Append(new Bold());
    }

    return new TableCell(
        props,
        new Paragraph(
            new ParagraphProperties(new SpacingBetweenLines { After = "0" }),
            new Run(runProps, new Text(text) { Space = SpaceProcessingModeValues.Preserve })
        )
    );
}

static void AddImage(
    MainDocumentPart mainPart,
    Body body,
    string imagePath,
    double maxWidthInches,
    ref uint imageId,
    string name)
{
    var imagePart = mainPart.AddImagePart(GetImagePartType(imagePath));
    using (var stream = File.OpenRead(imagePath))
    {
        imagePart.FeedData(stream);
    }

    var relId = mainPart.GetIdOfPart(imagePart);
    var (cx, cy) = CalculateImageDimensions(imagePath, maxWidthInches);
    var drawing = BuildDrawingElement(relId, cx, cy, imageId++, name);

    body.Append(
        new Paragraph(
            new ParagraphProperties(new Justification { Val = JustificationValues.Center }),
            new Run(drawing)
        )
    );
}

static Drawing BuildDrawingElement(string relId, long cx, long cy, uint docPropId, string name)
{
    var picture = new PIC.Picture(
        new PIC.NonVisualPictureProperties(
            new PIC.NonVisualDrawingProperties { Id = 0U, Name = name },
            new PIC.NonVisualPictureDrawingProperties()
        ),
        new PIC.BlipFill(
            new A.Blip
            {
                Embed = relId,
                CompressionState = A.BlipCompressionValues.Print
            },
            new A.Stretch(new A.FillRectangle())
        ),
        new PIC.ShapeProperties(
            new A.Transform2D(
                new A.Offset { X = 0L, Y = 0L },
                new A.Extents { Cx = cx, Cy = cy }
            ),
            new A.PresetGeometry(new A.AdjustValueList()) { Preset = A.ShapeTypeValues.Rectangle }
        )
    );

    return new Drawing(
        new DW.Inline(
            new DW.Extent { Cx = cx, Cy = cy },
            new DW.EffectExtent { LeftEdge = 0L, TopEdge = 0L, RightEdge = 0L, BottomEdge = 0L },
            new DW.DocProperties { Id = docPropId, Name = name, Description = name },
            new DW.NonVisualGraphicFrameDrawingProperties(new A.GraphicFrameLocks { NoChangeAspect = true }),
            new A.Graphic(
                new A.GraphicData(picture) { Uri = "http://schemas.openxmlformats.org/drawingml/2006/picture" }
            )
        )
        {
            DistanceFromTop = 0U,
            DistanceFromBottom = 0U,
            DistanceFromLeft = 0U,
            DistanceFromRight = 0U
        }
    );
}

static (long cx, long cy) CalculateImageDimensions(string imagePath, double maxWidthInches)
{
    const double defaultDpi = 96.0;
    const long emuPerInch = 914400L;
    var (widthPx, heightPx, dpiX, dpiY) = ReadImageMetadata(imagePath);
    var widthInches = widthPx / (dpiX <= 0 ? defaultDpi : dpiX);
    var heightInches = heightPx / (dpiY <= 0 ? defaultDpi : dpiY);

    if (widthInches > maxWidthInches)
    {
        var scale = maxWidthInches / widthInches;
        widthInches = maxWidthInches;
        heightInches *= scale;
    }

    return ((long)(widthInches * emuPerInch), (long)(heightInches * emuPerInch));
}

static (int widthPx, int heightPx, double dpiX, double dpiY) ReadImageMetadata(string imagePath)
{
    const double defaultDpi = 96.0;
    var header = new byte[32];
    using var fs = new FileStream(imagePath, FileMode.Open, FileAccess.Read);
    var bytesRead = fs.Read(header, 0, header.Length);

    if (bytesRead >= 24 &&
        header[0] == 0x89 && header[1] == 0x50 &&
        header[2] == 0x4E && header[3] == 0x47)
    {
        var width = (header[16] << 24) | (header[17] << 16) | (header[18] << 8) | header[19];
        var height = (header[20] << 24) | (header[21] << 16) | (header[22] << 8) | header[23];
        return (width, height, defaultDpi, defaultDpi);
    }

    if (bytesRead >= 2 && header[0] == 0xFF && header[1] == 0xD8)
    {
        fs.Position = 2;
        while (fs.Position < fs.Length - 1)
        {
            var b = fs.ReadByte();
            if (b != 0xFF)
            {
                continue;
            }

            var marker = fs.ReadByte();
            if (marker == -1)
            {
                break;
            }

            if (marker is 0xC0 or 0xC2)
            {
                var sof = new byte[7];
                if (fs.Read(sof, 0, 7) == 7)
                {
                    var height = (sof[3] << 8) | sof[4];
                    var width = (sof[5] << 8) | sof[6];
                    return (width, height, defaultDpi, defaultDpi);
                }
                break;
            }

            if (marker is not (0xD0 or 0xD1 or 0xD2 or 0xD3 or 0xD4 or 0xD5 or 0xD6 or 0xD7 or 0xD8 or 0xD9 or 0x01))
            {
                var lenBytes = new byte[2];
                if (fs.Read(lenBytes, 0, 2) < 2)
                {
                    break;
                }

                var len = (lenBytes[0] << 8) | lenBytes[1];
                if (len < 2)
                {
                    break;
                }

                fs.Position += len - 2;
            }
        }
    }

    return (1200, 800, defaultDpi, defaultDpi);
}

static PartTypeInfo GetImagePartType(string imagePath)
{
    return Path.GetExtension(imagePath).ToLowerInvariant() switch
    {
        ".png" => ImagePartType.Png,
        ".jpg" or ".jpeg" => ImagePartType.Jpeg,
        ".bmp" => ImagePartType.Bmp,
        ".gif" => ImagePartType.Gif,
        ".tif" or ".tiff" => ImagePartType.Tiff,
        _ => throw new NotSupportedException($"Unsupported image format: {Path.GetExtension(imagePath)}")
    };
}

static string[][] BuildTopChangeRows(ReportDigest digest)
{
    var rowCount = Math.Max(digest.TopImprovements.Count, digest.TopDeclines.Count);
    var rows = new List<string[]>();
    for (var i = 0; i < rowCount; i++)
    {
        var improvement = i < digest.TopImprovements.Count ? digest.TopImprovements[i] : null;
        var decline = i < digest.TopDeclines.Count ? digest.TopDeclines[i] : null;
        rows.Add(
            new[]
            {
                improvement?.SampleId ?? "-",
                improvement is null ? "-" : SignedMetric(improvement.Delta),
                decline?.SampleId ?? "-",
                decline is null ? "-" : SignedMetric(decline.Delta)
            }
        );
    }
    return rows.ToArray();
}

static string FormatMetric(double value) => value.ToString("F4", CultureInfo.InvariantCulture);
static string SignedMetric(double value) => value >= 0
    ? "+" + value.ToString("F4", CultureInfo.InvariantCulture)
    : value.ToString("F4", CultureInfo.InvariantCulture);
static string FormatPercent(double value) => (value * 100.0).ToString("F2", CultureInfo.InvariantCulture) + "%";
static string SignedPercent(double value) => value >= 0
    ? "+" + (value * 100.0).ToString("F2", CultureInfo.InvariantCulture) + "%"
    : (value * 100.0).ToString("F2", CultureInfo.InvariantCulture) + "%";

static ReportDigest LoadReportDigest(string reportDigestPath)
{
    using var doc = JsonDocument.Parse(File.ReadAllText(reportDigestPath));
    var root = doc.RootElement;
    return new ReportDigest
    {
        ZeroSummary = ParseSummary(root.GetProperty("zero_summary")),
        AdapterSummary = ParseSummary(root.GetProperty("adapter_summary")),
        DeltaRound1Iou = root.GetProperty("delta_round1_iou").GetDouble(),
        DeltaRound2Iou = root.GetProperty("delta_round2_iou").GetDouble(),
        DeltaImprovedRate = root.GetProperty("delta_improved_rate").GetDouble(),
        TopImprovements = ParseSampleDeltaList(root.GetProperty("top_improvements")),
        TopDeclines = ParseSampleDeltaList(root.GetProperty("top_declines"))
    };
}

static Summary ParseSummary(JsonElement element)
{
    return new Summary
    {
        DatasetName = element.GetProperty("dataset_name").GetString() ?? "",
        SampleCount = element.GetProperty("sample_count").GetInt32(),
        MeanRound1Iou = element.GetProperty("mean_round1_iou").GetDouble(),
        MeanRound2Iou = element.GetProperty("mean_round2_iou").GetDouble(),
        ImprovedRate = element.GetProperty("improved_rate").GetDouble(),
        Round1ActionCounts = ParseCountDict(element.GetProperty("round1_action_counts")),
        Round2ActionCounts = ParseCountDict(element.GetProperty("round2_action_counts"))
    };
}

static List<SampleDelta> ParseSampleDeltaList(JsonElement element)
{
    var items = new List<SampleDelta>();
    foreach (var row in element.EnumerateArray())
    {
        if (row.ValueKind != JsonValueKind.Array || row.GetArrayLength() < 2)
        {
            continue;
        }

        items.Add(new SampleDelta
        {
            SampleId = row[0].GetString() ?? "",
            Delta = row[1].GetDouble()
        });
    }

    return items;
}

static Dictionary<string, int> ParseCountDict(JsonElement element)
{
    var dict = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
    foreach (var prop in element.EnumerateObject())
    {
        dict[prop.Name] = prop.Value.GetInt32();
    }
    return dict;
}

static FullBatchSummary LoadFullBatchSummary(string fullBatchSummaryPath)
{
    using var doc = JsonDocument.Parse(File.ReadAllText(fullBatchSummaryPath));
    var root = doc.RootElement;
    var datasets = new Dictionary<string, BatchDatasetSummary>(StringComparer.OrdinalIgnoreCase);
    foreach (var prop in root.GetProperty("datasets").EnumerateObject())
    {
        datasets[prop.Name] = new BatchDatasetSummary
        {
            SampleCount = prop.Value.GetProperty("sample_count").GetInt32(),
            MeanManagerIou = prop.Value.GetProperty("mean_manager_iou").GetDouble(),
            MeanOracleIou = prop.Value.GetProperty("mean_oracle_iou").GetDouble(),
            ManagerOracleMatchRate = prop.Value.GetProperty("manager_oracle_match_rate").GetDouble(),
            MeanMaskAreaRatio = prop.Value.GetProperty("mean_mask_area_ratio").GetDouble(),
            MeanGtAreaRatio = prop.Value.GetProperty("mean_gt_area_ratio").GetDouble()
        };
    }

    var overall = root.GetProperty("overall");
    return new FullBatchSummary
    {
        Datasets = datasets,
        Overall = new BatchOverallSummary
        {
            SampleCount = overall.GetProperty("sample_count").GetInt32(),
            MeanManagerIou = overall.GetProperty("mean_manager_iou").GetDouble(),
            MeanOracleIou = overall.GetProperty("mean_oracle_iou").GetDouble(),
            ManagerOracleMatchRate = overall.GetProperty("manager_oracle_match_rate").GetDouble(),
            MeanMaskAreaRatio = overall.GetProperty("mean_mask_area_ratio").GetDouble(),
            MeanGtAreaRatio = overall.GetProperty("mean_gt_area_ratio").GetDouble()
        }
    };
}

static TrainState? ReadLastTrainState(string trainLogPath)
{
    TrainState? last = null;
    foreach (var line in File.ReadLines(trainLogPath))
    {
        if (string.IsNullOrWhiteSpace(line))
        {
            continue;
        }

        try
        {
            last = JsonSerializer.Deserialize<TrainState>(line, new JsonSerializerOptions
            {
                PropertyNameCaseInsensitive = true
            });
        }
        catch (JsonException)
        {
        }
    }

    return last;
}

static string ResolveRepoRoot(string[] args)
{
    if (args.Length > 0 && Directory.Exists(args[0]))
    {
        return Path.GetFullPath(args[0]);
    }

    return Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", ".."));
}

file sealed class TrainState
{
    public int Epoch { get; set; }
    public int Step { get; set; }
    public double Loss { get; set; }
}

file sealed class ReportDigest
{
    public Summary ZeroSummary { get; set; } = new();
    public Summary AdapterSummary { get; set; } = new();
    public double DeltaRound1Iou { get; set; }
    public double DeltaRound2Iou { get; set; }
    public double DeltaImprovedRate { get; set; }
    public List<SampleDelta> TopImprovements { get; set; } = [];
    public List<SampleDelta> TopDeclines { get; set; } = [];
}

file sealed class Summary
{
    public string DatasetName { get; set; } = "";
    public int SampleCount { get; set; }
    public double MeanRound1Iou { get; set; }
    public double MeanRound2Iou { get; set; }
    public double ImprovedRate { get; set; }
    public Dictionary<string, int> Round1ActionCounts { get; set; } = [];
    public Dictionary<string, int> Round2ActionCounts { get; set; } = [];
}

file sealed class SampleDelta
{
    public string SampleId { get; set; } = "";
    public double Delta { get; set; }
}

file sealed class FullBatchSummary
{
    public Dictionary<string, BatchDatasetSummary> Datasets { get; set; } = [];
    public BatchOverallSummary Overall { get; set; } = new();
}

file sealed class BatchDatasetSummary
{
    public int SampleCount { get; set; }
    public double MeanManagerIou { get; set; }
    public double MeanOracleIou { get; set; }
    public double ManagerOracleMatchRate { get; set; }
    public double MeanMaskAreaRatio { get; set; }
    public double MeanGtAreaRatio { get; set; }
}

file sealed class BatchOverallSummary
{
    public int SampleCount { get; set; }
    public double MeanManagerIou { get; set; }
    public double MeanOracleIou { get; set; }
    public double ManagerOracleMatchRate { get; set; }
    public double MeanMaskAreaRatio { get; set; }
    public double MeanGtAreaRatio { get; set; }
}
