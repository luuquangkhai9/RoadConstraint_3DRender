# Đẩy checkpoint đã sao lưu (server_results\paper_084\ckpt_backup\<run>\) lên server, vào
# ~/splatad_paper/work/median_084/ckpt/<run>/ để road_geometry/server/median_flat.py đo lại với độ sâu trung vị.
#
#   powershell -ExecutionPolicy Bypass -File road_geometry\server\push_ckpt.ps1                    # base + r1, gõ mật khẩu 1 lần
#   powershell -ExecutionPolicy Bypass -File road_geometry\server\push_ckpt.ps1 -Runs base,r1,e3
#
# Host có RequestTTY force + RemoteCommand nên không có scp/sftp. Script ghi một file lệnh (UTF-8, LF): phần đầu tạo
# bộ nhận Python trên server (nội dung road_geometry\server\recv_files.py), phần sau là các file dạng base64.
# File lệnh được đưa vào stdin của ssh như push_to_server.ps1. Mỗi file ~545 MB -> ~730 MB base64, nên một lần đẩy 2 run
# mất vài phút tới vài chục phút tuỳ đường mạng. Bên server chỉ nhận file khi đủ byte và đúng sha256.
param(
    [string]$HostAlias = "bcse-kit",
    [string[]]$Runs = @("base", "r1"),
    [string]$Backup = "server_results\paper_084\ckpt_backup",
    [string]$Dest = "work/median_084/ckpt",     # tính từ ~/splatad_paper
    [switch]$BuildOnly                          # chỉ tạo file lệnh (kiểm tra), không gửi
)
$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)   # gốc repo (chứa server_results\); script nằm ở road_geometry\<thư mục>\
$Tmp = Join-Path $env:TEMP "splatad_push"
New-Item -ItemType Directory -Force $Tmp | Out-Null
$Remote = Join-Path $Tmp "ckpt_remote.sh"
$Recv = Get-Content (Join-Path $Repo "road_geometry\server\recv_files.py") -Raw -Encoding UTF8
if ($Recv -match "(?m)^__SPLATAD_RECV_EOF__") { throw "recv_files.py chứa dấu kết thúc heredoc" }

# Danh sách file
$Files = @()
foreach ($r in $Runs) {
    $d = if ([IO.Path]::IsPathRooted($Backup)) { Join-Path $Backup $r } else { Join-Path $Repo (Join-Path $Backup $r) }
    $ck = Get-ChildItem $d -Filter "step-*.ckpt" -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -Last 1
    if (-not (Test-Path (Join-Path $d "config.yml")) -or -not $ck) { throw "Thiếu config.yml hoặc step-*.ckpt trong $d" }
    $Files += , @((Join-Path $d "config.yml"), "$Dest/$r/config.yml")
    $Files += , @($ck.FullName, "$Dest/$r/$($ck.Name)")
}

$Utf8 = New-Object Text.UTF8Encoding $false
$W = New-Object IO.StreamWriter($Remote, $false, $Utf8, 1MB)
$W.NewLine = "`n"
try {
    $W.WriteLine("stty -echo 2>/dev/null")
    $W.WriteLine("mkdir -p ~/splatad_paper && cat > ~/splatad_paper/.recv_files.py <<'__SPLATAD_RECV_EOF__'")
    $W.Write(($Recv -replace "`r`n", "`n").TrimEnd("`n") + "`n")
    $W.WriteLine("__SPLATAD_RECV_EOF__")
    $W.WriteLine("python3 ~/splatad_paper/.recv_files.py; stty echo 2>/dev/null")
    $Chunk = New-Object byte[] (57 * 16384)                    # bội của 57 byte -> mỗi dòng base64 đủ 76 ký tự
    foreach ($f in $Files) {
        $src, $rel = $f
        $size = (Get-Item $src).Length
        $sha = (Get-FileHash $src -Algorithm SHA256).Hash.ToLower()
        Write-Host ("  {0} -> {1} ({2:N0} MB, sha256 {3})" -f (Split-Path $src -Leaf), $rel, ($size / 1MB), $sha.Substring(0, 16))
        $W.WriteLine("FILE $rel $size $sha")
        $fs = [IO.File]::OpenRead($src)
        try {
            while (($n = $fs.Read($Chunk, 0, $Chunk.Length)) -gt 0) {
                $W.Write(([Convert]::ToBase64String($Chunk, 0, $n, [Base64FormattingOptions]::InsertLineBreaks) -replace "`r`n", "`n"))
                $W.Write("`n")
            }
        } finally { $fs.Close() }
        $W.WriteLine("END_FILE")
    }
    $W.WriteLine("ALL_DONE")
    $W.WriteLine("exit")
} finally { $W.Close() }
Write-Host ("File lệnh: {0:N0} MB ({1})" -f ((Get-Item $Remote).Length / 1MB), $Remote)
if ($BuildOnly) { exit 0 }

Write-Host "Kết nối ${HostAlias}: gõ mật khẩu khi được hỏi, rồi chờ. Server in tiến độ mỗi 100 MB."
$Out = Join-Path $Tmp "ckpt_out.txt"
[Console]::OutputEncoding = $Utf8
cmd /c "ssh $HostAlias < `"$Remote`"" | Tee-Object -FilePath $Out
$Text = (Get-Content $Out -Raw -Encoding UTF8) + ""
Remove-Item $Remote -ErrorAction SilentlyContinue
if ($Text -match "RECV_OK") {
    Write-Host "XONG. Trên server (trong tmux): nvidia-smi, rồi python3 ~/splatad_paper/server/median_flat.py --gpus <GPU rảnh>" -ForegroundColor Green
} else {
    Write-Host "Không thấy RECV_OK (xem $Out). Chạy lại lệnh này: file nào đã nhận đúng thì gửi lại cũng không sao." -ForegroundColor Yellow
    exit 1
}
