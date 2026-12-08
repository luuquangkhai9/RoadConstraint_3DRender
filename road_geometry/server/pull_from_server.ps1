# Kéo kết quả chế độ bài báo từ server về máy (qua SSH, không cần scp) -> server_results\<Work>\
# SAO LƯU TOÀN BỘ trước khi server reset: dùng  python road_geometry\server\backup_server.py  (tự tìm mọi run, đối chiếu sha256)
#
#   powershell -ExecutionPolicy Bypass -File road_geometry\server\pull_from_server.ps1                 # mọi kết quả + log + cấu hình (không checkpoint)
#   powershell -ExecutionPolicy Bypass -File road_geometry\server\pull_from_server.ps1 -ClipsOnly      # chỉ clips/
#   powershell -ExecutionPolicy Bypass -File road_geometry\server\pull_from_server.ps1 -Checkpoints    # checkpoint cuối, đã bỏ trạng thái optimizer
#   ... -Checkpoints -Runs "base r13"                                                      # chỉ một số model
#   powershell -ExecutionPolicy Bypass -File road_geometry\server\pull_from_server.ps1 -ClipsRaw -Runs base   # ảnh render từng frame (clips_raw/) của 1 model
#   ... -ClipsRaw -Runs "r13" -Cameras "front_camera back_camera" -NoDepth                # chỉ vài camera, bỏ depth .npy
#   powershell -ExecutionPolicy Bypass -File road_geometry\server\pull_from_server.ps1 -NoVideo        # bỏ file .mp4
#   powershell -ExecutionPolicy Bypass -File road_geometry\server\pull_from_server.ps1 -Work paper_084_r13_quick
#   ... -Work paper_084                                                                     # kết quả cũ (e2/e3, vòng cuối r1-r4)
#
# Mặc định lấy: compare/, visuals/, diag/, clips/, 01_segment_map/, logs/ (log mọi bước, loss, road_prior.npz),
# road_masks_084.npz, run_config.json, config.yml + dataparser_transforms.json của từng model.
# Không lấy: checkpoint (dùng -Checkpoints), ảnh render trung gian (raw/, vis_raw/, clips_raw/), dữ liệu PandaSet (tải lại được).
param(
    [string]$HostAlias = "bcse-kit",
    [string]$Work = "paper_084_r13",
    [switch]$NoVideo,
    [switch]$ClipsOnly,
    [switch]$Checkpoints,
    [switch]$ClipsRaw,           # ảnh render gốc từng frame của clip (clips_raw/)
    [string]$Runs = "base r1 r13",       # với -Checkpoints / -ClipsRaw, vd -Runs "base r13"
    [string]$Cameras = "",       # với -ClipsRaw: chỉ một số camera, vd -Cameras "front_camera back_camera"
    [switch]$NoDepth,            # với -ClipsRaw: bỏ depth/*.npy
    [switch]$BuildOnly,          # kiểm tra: chỉ tạo file lệnh
    [string]$TestOutput = ""     # kiểm tra: giải mã file output có sẵn thay vì gọi ssh
)
$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)   # gốc repo (chứa server_results\); script nằm ở road_geometry\<thư mục>\
$Tmp = Join-Path $env:TEMP "splatad_pull"
New-Item -ItemType Directory -Force $Tmp | Out-Null
$Remote = Join-Path $Tmp "remote.sh"
$Out = Join-Path $Tmp "pull_out.txt"
$Dest = Join-Path $Repo "server_results\$Work"

$Pre = ""
if ($Checkpoints) {
    $List = "ckpt_backup/manifest.json " + (($Runs -split "\s+" | Where-Object { $_ } | ForEach-Object { "ckpt_backup/$_" }) -join " ")   # chỉ gửi các model đã chọn
    # bước chuẩn bị trên server: chép checkpoint cuối, chỉ giữ trọng số model (bỏ optimizer -> nhỏ khoảng 3 lần)
    $Pre = "~/splatad_paper/envs/splatad/bin/python ~/splatad_paper/server/backup_ckpt.py --work ~/splatad_paper/work/$Work --runs $Runs >&2 && "
} elseif ($ClipsRaw) {
    # clips_raw/<model>/<camera>/{rgb_s0/*.png, depth/*.npy, frames.json}; base còn gt/*.png + common/*.npz
    $ms = $Runs -split "\s+" | Where-Object { $_ }
    $cs = $Cameras -split "\s+" | Where-Object { $_ }
    $List = (($ms | ForEach-Object { $m = $_; if ($cs) { $cs | ForEach-Object { "clips_raw/$m/$_" } } else { "clips_raw/$m" } }) -join " ")
} elseif ($ClipsOnly) {
    $List = "clips"
} else {
    $List = "run_config.json compare visuals diag clips 01_segment_map logs road_masks_*.npz " +
            "splatad_outputs/*/*/*/config.yml splatad_outputs/*/*/*/dataparser_transforms.json"
}
$Excl = ""
if ($NoVideo) { $Excl += "--exclude='*.mp4' " }
if ($ClipsRaw -and $NoDepth) { $Excl += "--exclude='*.npy' " }
$Z = if ($Checkpoints) { "cf" } else { "czf" }     # trọng số gần như không nén được -> không gzip cho nhanh

$Script = @"
stty -echo 2>/dev/null
T=`$HOME/.splatad_pull.tar; cd ~/splatad_paper/work/$Work && $Pre for p in $List; do [ -e "`$p" ] && echo "`$p"; done | tar $Z `$T $Excl -T - && echo "__PULL_""SIZE__ `$(du -h `$T | cut -f1) `$(sha256sum `$T | cut -c1-64)" && echo "__PULL_""BEGIN__" && base64 -w 76 `$T && echo "__PULL_""END__"
rm -f `$HOME/.splatad_pull.tar
stty echo 2>/dev/null
exit

"@ -replace "`r`n", "`n"
[IO.File]::WriteAllText($Remote, $Script, (New-Object Text.UTF8Encoding $false))
if ($BuildOnly) { Write-Host "Chỉ tạo $Remote"; exit 0 }

# Giải mã base64 theo dòng, ghi thẳng ra file (file hàng GB không nạp hết vào bộ nhớ được)
Add-Type -TypeDefinition @"
using System; using System.IO; using System.Text;
public static class B64Stream {
    public static long Decode(string inPath, string outPath, string begin, string end) {
        bool on = false, done = false; long n = 0; var sb = new StringBuilder();
        using (var sr = new StreamReader(inPath, Encoding.ASCII, false, 1 << 20))
        using (var fs = new FileStream(outPath, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20)) {
            string line;
            while ((line = sr.ReadLine()) != null) {
                if (!on) { if (line.Contains(begin)) on = true; continue; }
                if (line.Contains(end)) { done = true; break; }
                line = line.Trim();
                if (line.Length == 0) continue;
                sb.Append(line);
                if (sb.Length >= (1 << 22)) {
                    int L = sb.Length - sb.Length % 4;
                    byte[] b = Convert.FromBase64String(sb.ToString(0, L));
                    fs.Write(b, 0, b.Length); n += b.Length; sb.Remove(0, L);
                }
            }
            if (done && sb.Length > 0) { byte[] b = Convert.FromBase64String(sb.ToString()); fs.Write(b, 0, b.Length); n += b.Length; }
        }
        return (on && done) ? n : -1;
    }
}
"@

if ($TestOutput) { $Out = $TestOutput } else {
    $what = if ($Checkpoints) { "checkpoint ($Runs): chuẩn bị vài phút + truyền khoảng 30-60 phút" }
            elseif ($ClipsRaw) { "ảnh render từng frame ($List): khoảng 1 GB/model, truyền lâu" }
            elseif ($ClipsOnly) { "clip" } else { "kết quả" }
    Write-Host "Kết nối ${HostAlias} để lấy ${what}. Gõ mật khẩu rồi chờ; màn hình đứng yên là bình thường."
    Write-Host "Theo dõi dung lượng đã nhận: (Get-Item '$Out').Length / 1MB   (trong cửa sổ PowerShell khác)"
    cmd /c "ssh $HostAlias < `"$Remote`" > `"$Out`""
}
$m = Select-String -Path $Out -Pattern "__PULL_SIZE__ (\S+) ([0-9a-f]{64})" | Select-Object -First 1
if (-not $m) {
    Write-Host "Không thấy dữ liệu (xem cuối file $Out). Đúng thư mục work/$Work trên server chưa? Với -Checkpoints: đã đẩy code mới (backup_ckpt.py) chưa?" -ForegroundColor Yellow
    exit 1
}
$Size, $Want = $m.Matches[0].Groups[1].Value, $m.Matches[0].Groups[2].Value
$Tar = Join-Path $Tmp "results.tar"
try { $n = [B64Stream]::Decode($Out, $Tar, "__PULL_BEGIN__", "__PULL_END__") } catch { $n = -1 }
if ($n -lt 0) { Write-Host "Dữ liệu bị cắt giữa chừng hoặc lẫn ký tự lạ (mất kết nối?), chạy lại. Chi tiết: cuối file $Out" -ForegroundColor Red; exit 1 }
$Sha = (Get-FileHash $Tar -Algorithm SHA256).Hash.ToLower()
if ($Sha -ne $Want) { Write-Host "Sai sha256 (truyền lỗi), chạy lại." -ForegroundColor Red; exit 1 }
New-Item -ItemType Directory -Force $Dest | Out-Null
& tar.exe -xf $Tar -C $Dest
if ($LASTEXITCODE -ne 0) { throw "giải nén lỗi" }
if (-not $TestOutput) { Remove-Item $Out, $Tar -Force }      # file tạm lớn
Write-Host ("XONG ({0}) -> {1}" -f $Size, $Dest) -ForegroundColor Green
if ($Checkpoints) { Write-Host "Checkpoint: $Dest\ckpt_backup\ (xem manifest.json)" }
elseif ($ClipsRaw) { Write-Host "Ảnh từng frame: $Dest\clips_raw\<model>\<camera>\ (rgb_s0\, depth\, base: gt\, common\)" }
elseif ($ClipsOnly) { Write-Host "Mở: $Dest\clips\README.md" }
else { Write-Host "Mở: $Dest\compare\compare.md, $Dest\visuals\summary.md, $Dest\clips\README.md" }
