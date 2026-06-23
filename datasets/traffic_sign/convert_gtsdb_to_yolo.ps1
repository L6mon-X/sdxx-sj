param(
    [string]$SourceDir = "",
    [string]$OutputDir = "",
    [double]$TrainRatio = 0.70,
    [double]$ValRatio = 0.20
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $OutputDir = $PSScriptRoot
}

if ([string]::IsNullOrWhiteSpace($SourceDir)) {
    $workspaceRoot = Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..\..")
    $SourceDir = Join-Path $workspaceRoot "FullIJCNN2013"
}

$SourceDir = (Resolve-Path -LiteralPath $SourceDir).Path
$OutputDir = (Resolve-Path -LiteralPath $OutputDir).Path
$gtPath = Join-Path $SourceDir "gt.txt"

if (-not (Test-Path -LiteralPath $gtPath)) {
    throw "Missing GTSDB gt.txt: $gtPath"
}

$splitDirs = @(
    "images\train", "images\val", "images\test",
    "labels\train", "labels\val", "labels\test"
)

foreach ($rel in $splitDirs) {
    $dir = Join-Path $OutputDir $rel
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $existing = Get-ChildItem -File -LiteralPath $dir | Where-Object { $_.Name -ne "README.md" }
    if ($existing.Count -gt 0) {
        throw "Output directory is not empty: $dir"
    }
}

Add-Type -ReferencedAssemblies "System.Drawing" -TypeDefinition @"
using System;
using System.IO;
using System.Text;
using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;

public static class PpmJpegConverter
{
    private static bool IsWhite(byte b)
    {
        return b == 9 || b == 10 || b == 11 || b == 12 || b == 13 || b == 32;
    }

    private static string NextToken(byte[] bytes, ref int index)
    {
        while (index < bytes.Length)
        {
            while (index < bytes.Length && IsWhite(bytes[index])) index++;
            if (index < bytes.Length && bytes[index] == 35)
            {
                while (index < bytes.Length && bytes[index] != 10) index++;
                continue;
            }
            break;
        }

        int start = index;
        while (index < bytes.Length && !IsWhite(bytes[index])) index++;
        return Encoding.ASCII.GetString(bytes, start, index - start);
    }

    public static int[] SaveAsJpeg(string inputPath, string outputPath)
    {
        byte[] bytes = File.ReadAllBytes(inputPath);
        int index = 0;

        string magic = NextToken(bytes, ref index);
        if (magic != "P6") throw new Exception("Unsupported PPM magic: " + magic);

        int width = Int32.Parse(NextToken(bytes, ref index));
        int height = Int32.Parse(NextToken(bytes, ref index));
        int maxValue = Int32.Parse(NextToken(bytes, ref index));
        if (maxValue != 255) throw new Exception("Unsupported PPM max value: " + maxValue);

        if (index < bytes.Length && IsWhite(bytes[index])) index++;
        int expected = width * height * 3;
        while (index < bytes.Length && IsWhite(bytes[index]) && (bytes.Length - index) > expected) index++;
        if ((bytes.Length - index) < expected)
        {
            throw new Exception("PPM pixel data is shorter than expected: " + inputPath);
        }

        using (Bitmap bitmap = new Bitmap(width, height, PixelFormat.Format24bppRgb))
        {
            Rectangle rect = new Rectangle(0, 0, width, height);
            BitmapData data = bitmap.LockBits(rect, ImageLockMode.WriteOnly, PixelFormat.Format24bppRgb);

            try
            {
                int stride = data.Stride;
                int rowBytes = width * 3;
                byte[] dest = new byte[stride * height];

                for (int y = 0; y < height; y++)
                {
                    int src = index + y * rowBytes;
                    int dst = y * stride;
                    for (int x = 0; x < width; x++)
                    {
                        dest[dst] = bytes[src + 2];
                        dest[dst + 1] = bytes[src + 1];
                        dest[dst + 2] = bytes[src];
                        src += 3;
                        dst += 3;
                    }
                }

                Marshal.Copy(dest, 0, data.Scan0, dest.Length);
            }
            finally
            {
                bitmap.UnlockBits(data);
            }

            bitmap.Save(outputPath, ImageFormat.Jpeg);
        }

        return new int[] { width, height };
    }
}
"@

$classMap = @{}
foreach ($id in @(0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 15, 16)) { $classMap[$id] = 0 }
foreach ($id in @(11, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31)) { $classMap[$id] = 1 }
foreach ($id in @(33, 34, 35, 36, 37, 38, 39, 40)) { $classMap[$id] = 2 }

$annotations = @{}
$ignoredCounts = @{}

Get-Content -LiteralPath $gtPath | ForEach-Object {
    if ([string]::IsNullOrWhiteSpace($_)) { return }
    $parts = $_ -split ";"
    if ($parts.Count -ne 6) { throw "Bad gt.txt line: $_" }

    $imageName = $parts[0]
    $left = [int]$parts[1]
    $top = [int]$parts[2]
    $right = [int]$parts[3]
    $bottom = [int]$parts[4]
    $originalClass = [int]$parts[5]

    if (-not $classMap.ContainsKey($originalClass)) {
        if (-not $ignoredCounts.ContainsKey($originalClass)) { $ignoredCounts[$originalClass] = 0 }
        $ignoredCounts[$originalClass] += 1
        return
    }

    if (-not $annotations.ContainsKey($imageName)) {
        $annotations[$imageName] = New-Object System.Collections.Generic.List[object]
    }

    $annotations[$imageName].Add([PSCustomObject]@{
        class_id = $classMap[$originalClass]
        left = $left
        top = $top
        right = $right
        bottom = $bottom
        original_class = $originalClass
    })
}

$imageNames = @($annotations.Keys | Sort-Object)
if ($imageNames.Count -eq 0) {
    throw "No usable traffic sign annotations after class remapping."
}

$trainCount = [int][Math]::Floor($imageNames.Count * $TrainRatio)
$valCount = [int][Math]::Floor($imageNames.Count * $ValRatio)
$summary = @()
$metadata = New-Object System.Collections.Generic.List[string]
$metadata.Add("image_id,split,image_path,label_path,width,height,num_objects,class_counts,difficulty_tags,source,license,notes")

for ($i = 0; $i -lt $imageNames.Count; $i++) {
    $split = "test"
    if ($i -lt $trainCount) {
        $split = "train"
    } elseif ($i -lt ($trainCount + $valCount)) {
        $split = "val"
    }

    $imageName = $imageNames[$i]
    $sourceImage = Join-Path $SourceDir $imageName
    if (-not (Test-Path -LiteralPath $sourceImage)) {
        throw "Missing image referenced in gt.txt: $sourceImage"
    }

    $baseName = [IO.Path]::GetFileNameWithoutExtension($imageName)
    $targetImageRel = "images/$split/$baseName.jpg"
    $targetLabelRel = "labels/$split/$baseName.txt"
    $targetImage = Join-Path $OutputDir $targetImageRel
    $targetLabel = Join-Path $OutputDir $targetLabelRel

    $dimensions = [PpmJpegConverter]::SaveAsJpeg($sourceImage, $targetImage)
    $width = [double]$dimensions[0]
    $height = [double]$dimensions[1]

    $labelLines = New-Object System.Collections.Generic.List[string]
    $classCounts = @{ 0 = 0; 1 = 0; 2 = 0 }

    foreach ($ann in $annotations[$imageName]) {
        if ($ann.left -lt 0 -or $ann.top -lt 0 -or $ann.right -le $ann.left -or $ann.bottom -le $ann.top -or $ann.right -gt $width -or $ann.bottom -gt $height) {
            throw "Invalid bounding box in $imageName"
        }

        $xCenter = (($ann.left + $ann.right) / 2.0) / $width
        $yCenter = (($ann.top + $ann.bottom) / 2.0) / $height
        $boxWidth = ($ann.right - $ann.left) / $width
        $boxHeight = ($ann.bottom - $ann.top) / $height

        $labelLines.Add(("{0} {1:F6} {2:F6} {3:F6} {4:F6}" -f $ann.class_id, $xCenter, $yCenter, $boxWidth, $boxHeight))
        $classCounts[$ann.class_id] += 1
    }

    Set-Content -LiteralPath $targetLabel -Encoding ascii -Value $labelLines
    $classCountsText = "prohibitory=$($classCounts[0]);danger=$($classCounts[1]);mandatory=$($classCounts[2])"
    $metadata.Add(("{0},{1},{2},{3},{4},{5},{6},{7},,GTSDB,free-use,remapped_to_three_coarse_classes" -f $baseName, $split, $targetImageRel, $targetLabelRel, [int]$width, [int]$height, $labelLines.Count, $classCountsText))

    $summary += [PSCustomObject]@{
        split = $split
        image = $targetImageRel
        labels = $labelLines.Count
        prohibitory = $classCounts[0]
        danger = $classCounts[1]
        mandatory = $classCounts[2]
    }
}

Set-Content -LiteralPath (Join-Path $OutputDir "metadata.csv") -Encoding utf8 -Value $metadata

$qualityDir = Resolve-Path -LiteralPath (Join-Path $OutputDir "..\analysis\quality_check")
$summaryPath = Join-Path $qualityDir "traffic_sign_conversion_summary.csv"
$summary | Export-Csv -LiteralPath $summaryPath -NoTypeInformation -Encoding UTF8

$ignoredPath = Join-Path $qualityDir "traffic_sign_ignored_original_classes.csv"
$ignoredCounts.GetEnumerator() |
    Sort-Object Name |
    ForEach-Object { [PSCustomObject]@{ original_class_id = $_.Name; ignored_boxes = $_.Value } } |
    Export-Csv -LiteralPath $ignoredPath -NoTypeInformation -Encoding UTF8

$summary |
    Group-Object split |
    ForEach-Object {
        [PSCustomObject]@{
            split = $_.Name
            images = $_.Count
            boxes = ($_.Group | Measure-Object labels -Sum).Sum
            prohibitory = ($_.Group | Measure-Object prohibitory -Sum).Sum
            danger = ($_.Group | Measure-Object danger -Sum).Sum
            mandatory = ($_.Group | Measure-Object mandatory -Sum).Sum
        }
    } |
    Sort-Object split |
    Format-Table -AutoSize

Write-Host "Converted $($imageNames.Count) GTSDB images into YOLO format at $OutputDir"
Write-Host "Summary: $summaryPath"
Write-Host "Ignored classes: $ignoredPath"
