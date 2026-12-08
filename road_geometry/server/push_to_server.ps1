# Đẩy splatad_tools/ + server/ lên server GPU (~/splatad_paper) qua SSH, không cần scp.
#
#   powershell -ExecutionPolicy Bypass -File road_geometry\server\push_to_server.ps1              # tự gửi qua ssh, bạn chỉ gõ mật khẩu
#   powershell -ExecutionPolicy Bypass -File road_geometry\server\push_to_server.ps1 -Clipboard   # dự phòng: chép lệnh vào clipboard để dán
#
#   mặc định gửi mã chính road_geometry\ (bản đã tạo r1, r5, r13). Bản Kaggle cũ (road_geometry\archive\splatad_tools_kaggle) thiếu rs_warp.py, không đẩy được.
#
# Host SSH mặc định: bcse-kit (trong ~/.ssh/config). Host này có RequestTTY force + RemoteCommand nên scp/sftp không chạy;
# script gửi gói tar.gz dạng base64 qua stdin của phiên ssh, phía server giải mã bằng base64 -d rồi giải nén.
param(
    [string]$HostAlias = "bcse-kit",
    [string]$Source = "road_geometry",   # thư mục chứa splatad_tools\ + server\ (+ assets\), tính từ gốc repo
    [switch]$Clipboard,
    [switch]$BuildOnly      # chỉ tạo file lệnh (kiểm tra), không gửi
)
$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)   # gốc repo (chứa server_results\); script nằm ở road_geometry\<thư mục>\
$Tmp = Join-Path $env:TEMP "splatad_push"
New-Item -ItemType Directory -Force $Tmp | Out-Null
$Tgz = Join-Path $Tmp "bundle.tgz"
$Remote = Join-Path $Tmp "remote.sh"

$Src = (Resolve-Path (Join-Path $Repo $Source)).Path
$E2 = Join-Path $Src "splatad_tools\splatad_e2.py"
if ((Select-String -Path $E2 -Pattern "^from rs_warp import" -Quiet) -and -not (Test-Path (Join-Path $Src "splatad_tools\rs_warp.py"))) {
    throw "splatad_e2.py cần rs_warp.py nhưng file này không có: đẩy lên sẽ lỗi ngay khi train. Dùng -Source road_geometry (mã chính, mặc định)."
}
$Items = @("splatad_tools", "server") + @("assets" | Where-Object { Test-Path (Join-Path $Src $_) })

# 1) Đóng gói (bỏ __pycache__, *.ps1 (chạy trên máy bạn) và build_notebooks.py: chỉ dùng để tạo notebook Kaggle)
Push-Location $Src
try {
    & tar.exe -czf $Tgz --exclude=__pycache__ --exclude=build_notebooks.py --exclude=*.ps1 $Items
    if ($LASTEXITCODE -ne 0) { throw "tar lỗi" }
} finally { Pop-Location }
$Bytes = [IO.File]::ReadAllBytes($Tgz)
$Sha = (Get-FileHash $Tgz -Algorithm SHA256).Hash.ToLower()
$B64 = [Convert]::ToBase64String($Bytes, [Base64FormattingOptions]::InsertLineBreaks) -replace "`r`n", "`n"
Write-Host ("Gói: {0:N0} byte, sha256 {1}" -f $Bytes.Length, $Sha.Substring(0, 16))

# 2) Lệnh chạy phía server (xuống dòng kiểu Unix, không BOM)
$Script = @"
stty -echo 2>/dev/null
mkdir -p ~/splatad_paper && cd ~/splatad_paper && cat > .push.b64 <<'__SPLATAD_PUSH_EOF__'
$B64
__SPLATAD_PUSH_EOF__
base64 -d .push.b64 > .push.tgz && echo "$Sha  .push.tgz" | sha256sum -c --status && tar xzf .push.tgz && sed -i 's/\r`$//' server/*.sh server/*.py && rm -f .push.b64 .push.tgz && chmod +x server/*.sh server/*.py && echo "PUSH_""OK `$(ls splatad_tools/*.py server/* | wc -l) file -> `$HOME/splatad_paper" || echo "PUSH_""FAILED"
stty echo 2>/dev/null

"@ -replace "`r`n", "`n"
[IO.File]::WriteAllText($Remote, $Script + "exit`n", (New-Object Text.UTF8Encoding $false))

if ($BuildOnly) { Write-Host "Chỉ tạo $Remote"; exit 0 }
if ($Clipboard) {
    Set-Clipboard -Value $Script
    Write-Host "Đã chép lệnh vào clipboard. Làm tiếp:"
    Write-Host "  1) ssh $HostAlias   (đăng nhập như bình thường)"
    Write-Host "  2) Dán (chuột phải hoặc Ctrl+Shift+V), chờ hiện PUSH_OK"
    exit 0
}

# 3) Gửi: stdin của ssh là file lệnh; mật khẩu vẫn gõ ở cửa sổ này
Write-Host "Kết nối ${HostAlias}: gõ mật khẩu khi được hỏi, rồi chờ (vài chục giây, màn hình đứng yên là bình thường)..."
$Out = Join-Path $Tmp "push_out.txt"
cmd /c "ssh $HostAlias < `"$Remote`" > `"$Out`""
$Text = Get-Content $Out -Raw -Encoding UTF8
if ($null -eq $Text) { $Text = "" }
[regex]::Matches($Text, "PUSH_(OK|FAILED)[^`r`n]*") | ForEach-Object { Write-Host $_.Value }
if ($Text -match "PUSH_OK") {
    Write-Host "XONG. Trên server: bash ~/splatad_paper/server/setup_env.sh" -ForegroundColor Green
} else {
    Write-Host "Không thấy PUSH_OK (xem $Out). Thử cách dự phòng: thêm -Clipboard" -ForegroundColor Yellow
    exit 1
}
