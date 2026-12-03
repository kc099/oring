// GeoCheck: run RoboViz's own CAM1/CAM2 geometry (YOLO contour = Cam1GeoMethod "yolo", MeasureCam2, edge check,
// NormalizeMeasurements, ThresholdConfig.Evaluate) on image folders, exactly as InspectionService.RunGeoEvaluation does.
//
//   GeoCheck --assets <RoboViz Assets dir with the 4 *_measurements_stats.csv> --out results.csv
//            "M1|CAM1|good|<folder>" "M2|CAM2|bad|<folder>" ...      (folders are searched recursively for *.bmp)
//
// Verdicts are written for the image's own model AND for the other model (to see what a wrong model button does).
using System.IO;
using System.Drawing;
using System.Drawing.Imaging;
using System.Globalization;
using System.Text;
using RoboViz;

string Get(string k) { int i = Array.IndexOf(args, k); return i >= 0 && i + 1 < args.Length ? args[i + 1] : throw new ArgumentException($"missing {k}"); }
string assets = Get("--assets"), outPath = Get("--out");
var specs = args.Where(a => a.Count(c => c == '|') == 3).ToList();

var yolo = new YoloContourDetector();
yolo.LoadModel(Path.Combine(AppContext.BaseDirectory, "Assets", "yolo11n_seg_contour.onnx"));
OringMeasurement.SetCam2YoloDetector(yolo);

var thr = new Dictionary<(string model, string cam), Dictionary<string, MetricThreshold>>();
foreach (var m in new[] { "M1", "M2" })
    foreach (var (cam, port) in new[] { ("CAM1", 3001), ("CAM2", 3002) })
        thr[(m, cam)] = ThresholdConfig.LoadThresholdsFromCsv(Path.Combine(assets, $"model{m[1]}_{port}_measurements_stats.csv"));
foreach (var ((m, cam), t) in thr)
    Console.WriteLine($"{m} {cam}: inner lo {t["inner_radius"].Lo}, outer hi {t["outer_radius"].Hi}, circ_o lo {t["circularity_outer"].Lo}, " +
                      $"circ_i lo {t["circularity_inner"].Lo}, center hi {t["center_dist"].Hi}, ecc hi {t["eccentricity_pct"].Hi}, min_wall lo {t["min_wall"].Lo}");

var inv = CultureInfo.InvariantCulture;
string F(double? v) => v.HasValue ? v.Value.ToString("F3", inv) : "";
var sb = new StringBuilder("model,cam,class,date,file,path,w,h,mean_grey,status,n_dets,dets_class_area,outer_r,inner_r,center_dist,ecc_pct,circ_outer,circ_inner,min_wall," +
                           "verdict_own,reasons_own,verdict_other,reasons_other\n");
int n = 0;
var sw = System.Diagnostics.Stopwatch.StartNew();
foreach (var spec in specs)
{
    var p = spec.Split('|');
    string model = p[0], cam = p[1], cls = p[2], dir = p[3];
    string other = model == "M1" ? "M2" : "M1";
    var files = Directory.GetFiles(dir, "*.bmp", SearchOption.AllDirectories).OrderBy(f => f, StringComparer.OrdinalIgnoreCase).ToList();
    Console.WriteLine($"{spec}: {files.Count} images");
    foreach (var f in files)
    {
        using var bmp = LoadMono(f);
        double grey = MeanGrey(bmp);
        var dets = yolo.DetectContours(bmp, out _);
        dets.Sort((a, b) => b.ContourArea.CompareTo(a.ContourArea));
        string detInfo = string.Join(";", dets.Select(d => $"c{d.ClassId}:{d.ContourArea:F0}:{d.Confidence:F2}"));
        var geo = OringMeasurement.MeasureCam2(bmp);
        string status, vOwn = "", rOwn = "", vOth = "", rOth = "";
        if (geo == null) { status = "contour_failed"; vOwn = vOth = "REJECT"; rOwn = rOth = "Contour detection failed"; }
        else
        {
            int farMargin = 8 + YoloContourDetector.CellSize(bmp.Width, bmp.Height);
            if (geo.OuterContour != null && OringMeasurement.IsContourClipped(geo.OuterContour, bmp.Width, bmp.Height, 8, farMargin))
            { status = "edge_skipped"; vOwn = vOth = "PASS(geo skipped)"; }
            else
            {
                status = "measured";
                var normed = ThresholdConfig.NormalizeMeasurements(geo.ToDictionary(), ThresholdConfig.ComputeResolutionScale(bmp.Width, bmp.Height));
                var a = ThresholdConfig.Evaluate(normed, thr[(model, cam)]);
                var b = ThresholdConfig.Evaluate(normed, thr[(other, cam)]);
                (vOwn, rOwn, vOth, rOth) = (a.Verdict, string.Join(" | ", a.FailReasons), b.Verdict, string.Join(" | ", b.FailReasons));
            }
        }
        sb.AppendLine(string.Join(",", model, cam, cls, Path.GetFileName(Path.GetDirectoryName(f)), Path.GetFileName(f), "\"" + f + "\"",
            bmp.Width, bmp.Height, grey.ToString("F1", inv), status, dets.Count, detInfo,
            F(geo?.OuterRadius), F(geo?.InnerRadius), F(geo?.CenterDist), F(geo?.EccentricityPct), F(geo?.CircularityOuter), F(geo?.CircularityInner), F(geo?.MinWall),
            vOwn, "\"" + rOwn + "\"", vOth, "\"" + rOth + "\""));
        if (++n % 100 == 0) Console.WriteLine($"  {n} images, {sw.Elapsed.TotalSeconds:F0} s");
    }
}
File.WriteAllText(outPath, sb.ToString());
Console.WriteLine($"{n} images -> {outPath} ({sw.Elapsed.TotalSeconds:F0} s)");
return 0;

static Bitmap LoadMono(string path)
{
    // same as RoboViz.Bench: decode fully, keep the 8bpp indexed format the camera SDK produces
    using var fs = File.OpenRead(path);
    using var tmp = new Bitmap(fs);
    return tmp.Clone(new Rectangle(0, 0, tmp.Width, tmp.Height), tmp.PixelFormat);
}

static unsafe double MeanGrey(Bitmap b)
{
    if (b.PixelFormat != PixelFormat.Format8bppIndexed) return -1;
    var d = b.LockBits(new Rectangle(0, 0, b.Width, b.Height), ImageLockMode.ReadOnly, b.PixelFormat);
    try
    {
        long s = 0;
        byte* p0 = (byte*)d.Scan0;
        for (int y = 0; y < b.Height; y += 4) { byte* row = p0 + (long)y * d.Stride; for (int x = 0; x < b.Width; x += 4) s += row[x]; }
        return s / (double)(((b.Height + 3) / 4) * ((b.Width + 3) / 4));
    }
    finally { b.UnlockBits(d); }
}
