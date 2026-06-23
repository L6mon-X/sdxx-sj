param(
    [string]$DatasetDir = "",
    [int]$TargetTrainImages = 5000,
    [int]$Seed = 20260608
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($DatasetDir)) {
    $DatasetDir = $PSScriptRoot
}

$DatasetDir = (Resolve-Path -LiteralPath $DatasetDir).Path
$trainImagesDir = Join-Path $DatasetDir "images\train"
$trainLabelsDir = Join-Path $DatasetDir "labels\train"
$qualityDir = Resolve-Path -LiteralPath (Join-Path $DatasetDir "..\analysis\quality_check")

if (-not (Test-Path -LiteralPath $trainImagesDir)) { throw "Missing train images dir: $trainImagesDir" }
if (-not (Test-Path -LiteralPath $trainLabelsDir)) { throw "Missing train labels dir: $trainLabelsDir" }

Add-Type -ReferencedAssemblies "System.Drawing" -TypeDefinition @"
using System;
using System.IO;
using System.Linq;
using System.Text;
using System.Globalization;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;

public static class TrafficSignAugmenter
{
    private class Box
    {
        public int ClassId;
        public double X;
        public double Y;
        public double W;
        public double H;
    }

    private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

    public static bool Augment(string imagePath, string labelPath, string outputImagePath, string outputLabelPath, int seed)
    {
        List<Box> boxes = ReadBoxes(labelPath);
        if (boxes.Count == 0) return false;

        using (Bitmap src = new Bitmap(imagePath))
        {
            int width = src.Width;
            int height = src.Height;
            Random rng = new Random(seed);

            bool flip = rng.NextDouble() < 0.50;
            float scale = (float)(0.88 + rng.NextDouble() * 0.24);
            float angle = (float)(-8.0 + rng.NextDouble() * 16.0);
            float dx = (float)((rng.NextDouble() * 2.0 - 1.0) * width * 0.06);
            float dy = (float)((rng.NextDouble() * 2.0 - 1.0) * height * 0.06);
            float contrast = (float)(0.88 + rng.NextDouble() * 0.24);
            float brightness = (float)(-0.08 + rng.NextDouble() * 0.16);

            using (Bitmap dst = new Bitmap(width, height, PixelFormat.Format24bppRgb))
            using (Graphics g = Graphics.FromImage(dst))
            {
                g.Clear(Color.FromArgb(118, 118, 118));
                g.InterpolationMode = InterpolationMode.HighQualityBicubic;
                g.SmoothingMode = SmoothingMode.HighQuality;
                g.PixelOffsetMode = PixelOffsetMode.HighQuality;

                using (Matrix matrix = BuildMatrix(width, height, flip, scale, angle, dx, dy))
                using (ImageAttributes attrs = BuildColorAttributes(contrast, brightness))
                {
                    g.Transform = matrix;
                    Rectangle rect = new Rectangle(0, 0, width, height);
                    g.DrawImage(src, rect, 0, 0, width, height, GraphicsUnit.Pixel, attrs);

                    List<string> lines = TransformBoxes(boxes, matrix, width, height);
                    if (lines.Count == 0) return false;

                    SaveJpeg(dst, outputImagePath, 90L);
                    File.WriteAllLines(outputLabelPath, lines.ToArray(), Encoding.ASCII);
                }
            }
        }

        return true;
    }

    private static List<Box> ReadBoxes(string labelPath)
    {
        List<Box> boxes = new List<Box>();
        foreach (string raw in File.ReadAllLines(labelPath))
        {
            string line = raw.Trim();
            if (line.Length == 0) continue;
            string[] p = line.Split(new char[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
            if (p.Length != 5) throw new Exception("Bad YOLO label line in " + labelPath + ": " + line);
            boxes.Add(new Box {
                ClassId = Int32.Parse(p[0], Inv),
                X = Double.Parse(p[1], Inv),
                Y = Double.Parse(p[2], Inv),
                W = Double.Parse(p[3], Inv),
                H = Double.Parse(p[4], Inv)
            });
        }
        return boxes;
    }

    private static Matrix BuildMatrix(int width, int height, bool flip, float scale, float angle, float dx, float dy)
    {
        Matrix matrix = new Matrix();
        matrix.Translate(-width / 2.0f, -height / 2.0f, MatrixOrder.Append);
        matrix.Scale(flip ? -scale : scale, scale, MatrixOrder.Append);
        matrix.Rotate(angle, MatrixOrder.Append);
        matrix.Translate(width / 2.0f + dx, height / 2.0f + dy, MatrixOrder.Append);
        return matrix;
    }

    private static ImageAttributes BuildColorAttributes(float contrast, float brightness)
    {
        float translate = brightness + 0.5f * (1.0f - contrast);
        ColorMatrix matrix = new ColorMatrix(new float[][] {
            new float[] { contrast, 0, 0, 0, 0 },
            new float[] { 0, contrast, 0, 0, 0 },
            new float[] { 0, 0, contrast, 0, 0 },
            new float[] { 0, 0, 0, 1, 0 },
            new float[] { translate, translate, translate, 0, 1 }
        });

        ImageAttributes attrs = new ImageAttributes();
        attrs.SetColorMatrix(matrix, ColorMatrixFlag.Default, ColorAdjustType.Bitmap);
        return attrs;
    }

    private static List<string> TransformBoxes(List<Box> boxes, Matrix matrix, int width, int height)
    {
        List<string> output = new List<string>();

        foreach (Box box in boxes)
        {
            double left = (box.X - box.W / 2.0) * width;
            double top = (box.Y - box.H / 2.0) * height;
            double right = (box.X + box.W / 2.0) * width;
            double bottom = (box.Y + box.H / 2.0) * height;

            PointF[] pts = new PointF[] {
                new PointF((float)left, (float)top),
                new PointF((float)right, (float)top),
                new PointF((float)right, (float)bottom),
                new PointF((float)left, (float)bottom)
            };

            matrix.TransformPoints(pts);

            float minX = pts.Min(p => p.X);
            float minY = pts.Min(p => p.Y);
            float maxX = pts.Max(p => p.X);
            float maxY = pts.Max(p => p.Y);

            minX = Math.Max(0, Math.Min(width, minX));
            minY = Math.Max(0, Math.Min(height, minY));
            maxX = Math.Max(0, Math.Min(width, maxX));
            maxY = Math.Max(0, Math.Min(height, maxY));

            float bw = maxX - minX;
            float bh = maxY - minY;
            if (bw < 3 || bh < 3) continue;

            double xCenter = (minX + maxX) / 2.0 / width;
            double yCenter = (minY + maxY) / 2.0 / height;
            double normW = bw / width;
            double normH = bh / height;

            output.Add(String.Format(Inv, "{0} {1:F6} {2:F6} {3:F6} {4:F6}", box.ClassId, xCenter, yCenter, normW, normH));
        }

        return output;
    }

    private static void SaveJpeg(Bitmap bitmap, string path, long quality)
    {
        ImageCodecInfo jpgEncoder = ImageCodecInfo.GetImageDecoders().First(c => c.FormatID == ImageFormat.Jpeg.Guid);
        EncoderParameters encParams = new EncoderParameters(1);
        encParams.Param[0] = new EncoderParameter(System.Drawing.Imaging.Encoder.Quality, quality);
        bitmap.Save(path, jpgEncoder, encParams);
    }
}
"@

$originalImages = @(Get-ChildItem -File -LiteralPath $trainImagesDir |
    Where-Object { $_.Extension -in ".jpg", ".jpeg", ".png" -and $_.BaseName -notlike "aug_*" } |
    Sort-Object Name)

if ($originalImages.Count -eq 0) {
    throw "No clean training images found in $trainImagesDir"
}

$currentImages = @(Get-ChildItem -File -LiteralPath $trainImagesDir |
    Where-Object { $_.Extension -in ".jpg", ".jpeg", ".png" }).Count

if ($currentImages -ge $TargetTrainImages) {
    Write-Host "Train image count is already $currentImages, target is $TargetTrainImages. Nothing to do."
    exit 0
}

$need = $TargetTrainImages - $currentImages
$rng = New-Object System.Random($Seed)
$created = 0
$attempts = 0
$maxAttempts = $need * 8
$log = New-Object System.Collections.Generic.List[string]
$log.Add("output_image,source_image,output_label,source_label,seed")

Write-Host "Clean train images: $($originalImages.Count)"
Write-Host "Current train images: $currentImages"
Write-Host "Need augmented images: $need"

while ($created -lt $need -and $attempts -lt $maxAttempts) {
    $attempts++
    $srcImage = $originalImages[$rng.Next(0, $originalImages.Count)]
    $srcLabel = Join-Path $trainLabelsDir ($srcImage.BaseName + ".txt")
    if (-not (Test-Path -LiteralPath $srcLabel)) {
        throw "Missing label for source image: $($srcImage.FullName)"
    }

    $augIndex = $currentImages + $created + 1
    $outBase = "aug_{0:D5}_{1}" -f $augIndex, $srcImage.BaseName
    $outImage = Join-Path $trainImagesDir ($outBase + ".jpg")
    $outLabel = Join-Path $trainLabelsDir ($outBase + ".txt")

    if ((Test-Path -LiteralPath $outImage) -or (Test-Path -LiteralPath $outLabel)) {
        continue
    }

    $thisSeed = $Seed + $attempts * 17
    $ok = [TrafficSignAugmenter]::Augment($srcImage.FullName, $srcLabel, $outImage, $outLabel, $thisSeed)
    if ($ok) {
        $created++
        $log.Add(("{0},{1},{2},{3},{4}" -f ("images/train/" + [IO.Path]::GetFileName($outImage)), ("images/train/" + $srcImage.Name), ("labels/train/" + [IO.Path]::GetFileName($outLabel)), ("labels/train/" + [IO.Path]::GetFileName($srcLabel)), $thisSeed))
        if ($created % 500 -eq 0) {
            Write-Host "Created $created / $need augmented images"
        }
    }
}

if ($created -lt $need) {
    throw "Only created $created augmented images after $attempts attempts; target needed $need."
}

$logPath = Join-Path $qualityDir "traffic_sign_augmentation_log.csv"
Set-Content -LiteralPath $logPath -Encoding utf8 -Value $log

Write-Host "Created $created augmented train images."
Write-Host "Augmentation log: $logPath"
