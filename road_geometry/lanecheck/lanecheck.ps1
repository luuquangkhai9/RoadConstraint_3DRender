# Bước 0: kiểm chứng lỗi độ sâu camera phải khi dịch làn (lane_depth_check.py) trên server, không train lại.
#
#   powershell -ExecutionPolicy Bypass -File road_geometry\lanecheck\lanecheck.ps1          # gửi mã vào ~/splatad_paper/lanecheck (không tự chạy)
#   powershell -ExecutionPolicy Bypass -File road_geometry\lanecheck\lanecheck.ps1 -Pull    # kéo out/ + log đo + log train r6/r7 về server_results\lanecheck
#   powershell -ExecutionPolicy Bypass -File road_geometry\lanecheck\lanecheck.ps1 -PullFigs  # kéo bộ ảnh báo cáo figs/ (lc.sh fig) về server_results\lanecheck\figs
#   powershell -ExecutionPolicy Bypass -File road_geometry\lanecheck\lanecheck.ps1 -PullCkpt r6   # kéo checkpoint gọn (~550 MB, chỉ trọng số) về
#                                                       server_results\paper_084_r6\ckpt_backup\r6 (render / đo lại được, không train tiếp được)
# Chạy đo trên server: bash ~/splatad_paper/lanecheck/lc.sh test | r1 | all | show
#
# Chỉ ghi vào ~/splatad_paper/lanecheck trên server (không đụng splatad_tools/, work/). Bạn chỉ gõ mật khẩu.
param(
    [string]$HostAlias = "bcse-kit",
    [switch]$Pull,
    [switch]$PullFigs,
    [string]$PullCkpt = "",
    [switch]$BuildOnly
)
$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)   # gốc repo (chứa server_results\); script nằm ở road_geometry\<thư mục>\
$Tmp = Join-Path $env:TEMP "splatad_lanecheck"
New-Item -ItemType Directory -Force $Tmp | Out-Null
$Remote = Join-Path $Tmp "remote.sh"
$Out = Join-Path $Tmp ($(if ($PullCkpt) { "ckpt_out.txt" } elseif ($PullFigs) { "figs_out.txt" } elseif ($Pull) { "pull_out.txt" } else { "push_out.txt" }))
$Py = "$env:LOCALAPPDATA\Python\bin\python.exe"
if (-not (Test-Path $Py)) { $Py = "python" }

if ($PullFigs) {
    $Dst = Join-Path $Repo "server_results\lanecheck"
    $Script = @"
stty -echo 2>/dev/null
cd ~/splatad_paper/lanecheck 2>/dev/null || { echo "LC_NO_DIR"; exit; }
if [ ! -f figs/index.txt ]; then echo "LC_NO_FIGS (chưa chạy xong: bash lc.sh fig)"; else
  rm -f .figs.tar; tar cf .figs.tar figs log_figs.txt && echo "__LC_SHA__ `$(sha256sum .figs.tar | cut -d' ' -f1)" && echo "__LC_B64_BEGIN__" && base64 .figs.tar && echo "__LC_B64_END__"
  rm -f .figs.tar
fi
stty echo 2>/dev/null

"@
} elseif ($PullCkpt) {
    if ($PullCkpt -notmatch '^[A-Za-z0-9_]+$') { throw "Tên run lạ: $PullCkpt" }
    $Dst = Join-Path $Repo "server_results\paper_084_r6\ckpt_backup"
    $Script = @"
stty -echo 2>/dev/null
cd ~/splatad_paper/lanecheck 2>/dev/null || { echo "LC_NO_DIR"; exit; }
CFG=`$(bash find_cfg.sh $PullCkpt)
if [ -z "`$CFG" ]; then echo "LC_NO_CKPT $PullCkpt (chưa train xong bước 30000?)"; else
  D=`$(dirname "`$CFG"); rm -rf .ck .ck.tar; mkdir -p .ck/$PullCkpt
  ~/splatad_paper/envs/splatad/bin/python -c "import torch,sys; kw={'weights_only':False} if 'weights_only' in torch.load.__code__.co_varnames else {}; c=torch.load(sys.argv[1],map_location='cpu',**kw); torch.save({'step':c['step'],'pipeline':c['pipeline']},sys.argv[2])" "`$D/nerfstudio_models/step-000030000.ckpt" .ck/$PullCkpt/step-000030000.ckpt     && cp "`$D/config.yml" .ck/$PullCkpt/ && tar cf .ck.tar -C .ck $PullCkpt     && echo "__LC_SHA__ `$(sha256sum .ck.tar | cut -d' ' -f1)" && echo "__LC_B64_BEGIN__" && base64 .ck.tar && echo "__LC_B64_END__"
  rm -rf .ck .ck.tar
fi
stty echo 2>/dev/null

"@
} elseif (-not $Pull) {
    $Stage = Join-Path $Tmp "stage"
    if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
    New-Item -ItemType Directory -Force $Stage | Out-Null
    Copy-Item (Join-Path $Repo "road_geometry\splatad_tools\*.py") $Stage
    Copy-Item (Join-Path $PSScriptRoot "lane_depth_check.py"), (Join-Path $PSScriptRoot "lane_weight_check.py"), (Join-Path $PSScriptRoot "lane_center_check.py"), (Join-Path $PSScriptRoot "lane_leak_check.py"), (Join-Path $PSScriptRoot "lane_viz.py"), (Join-Path $PSScriptRoot "gauss_strips.py"), (Join-Path $PSScriptRoot "diag.sh"),(Join-Path $PSScriptRoot "lc.sh"), (Join-Path $PSScriptRoot "train.sh"), (Join-Path $PSScriptRoot "ev.sh"), (Join-Path $PSScriptRoot "all.sh"),(Join-Path $PSScriptRoot "find_cfg.sh") $Stage
    Copy-Item (Join-Path $Repo "server_results\paper_084\logs\r1\road_prior.npz") $Stage
    $Tgz = Join-Path $Tmp "bundle.tgz"
    Push-Location $Stage
    $WinTar = Join-Path $env:SystemRoot "System32/tar.exe"     # tar của Windows (không lấy nhầm tar của Git)
    try { & $WinTar -czf $Tgz *; if ($LASTEXITCODE -ne 0) { throw "tar lỗi" } } finally { Pop-Location }
    $Sha = (Get-FileHash $Tgz -Algorithm SHA256).Hash.ToLower()
    $B64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes($Tgz), [Base64FormattingOptions]::InsertLineBreaks) -replace "`r`n", "`n"
    Write-Host ("Gói: {0:N0} byte" -f (Get-Item $Tgz).Length)
    $Script = @"
stty -echo 2>/dev/null
mkdir -p ~/splatad_paper/lanecheck && cd ~/splatad_paper/lanecheck && cat > .b64 <<'__LC_EOF__'
$B64
__LC_EOF__
base64 -d .b64 > .tgz && echo "$Sha  .tgz" | sha256sum -c --status && tar xzf .tgz && rm -f .b64 .tgz && sed -i 's/\r`$//' *.sh && echo "LC_UNPACK_OK" || echo "LC_UNPACK_FAILED"
rm -f run.sh
for r in r1 r5; do echo "== checkpoint `$r: `$(bash find_cfg.sh `$r)"; done
echo "LC_SENT"
stty echo 2>/dev/null

"@
} else {
    $Dst = Join-Path $Repo "server_results\lanecheck"
    $Script = @"
stty -echo 2>/dev/null
cd ~/splatad_paper/lanecheck 2>/dev/null || { echo "LC_NO_DIR"; exit; }
rm -rf .pull .res.tgz; mkdir -p .pull
[ -d out ] && cp -r out .pull/; [ -d eval ] && cp -r eval .pull/; [ -d viz ] && cp -r viz .pull/; cp log_*.txt .pull/ 2>/dev/null
[ -d diag ] && mkdir -p .pull/diag && (cd diag && find . -type f ! -name '*.mp4' ! -path '*/stills/*' -exec cp --parents {} ../.pull/diag/ \;)
for w in ~/splatad_paper/work/paper_084_r6*; do
  [ -d "`$w/logs" ] || continue; b=`$(basename "`$w"); mkdir -p ".pull/train/`$b"
  for d in "`$w"/logs/*/; do r=`$(basename "`$d"); mkdir -p ".pull/train/`$b/`$r"; cp "`$d"e2_log.jsonl "`$d"e2_config.json ".pull/train/`$b/`$r/" 2>/dev/null; done
  for f in "`$w"/logs/train_*.log; do [ -f "`$f" ] || continue
    grep -aE "^\[E2\]|^\[E3\]|Error|Traceback|out of memory" "`$f" | tail -400 > ".pull/train/`$b/`$(basename "`$f")"
    tail -c 20000 "`$f" > ".pull/train/`$b/`$(basename "`$f" .log)_cuoi.txt"; done
  ls -l "`$w"/splatad_outputs/*/splatad/*/nerfstudio_models/ > ".pull/train/`$b/checkpoints.txt" 2>&1
done
if [ -n "`$(ls -A .pull)" ]; then tar czf .res.tgz -C .pull . && echo "__LC_SHA__ `$(sha256sum .res.tgz | cut -d' ' -f1)" && echo "__LC_B64_BEGIN__" && base64 .res.tgz && echo "__LC_B64_END__"
else echo "LC_NOTHING (chưa có kết quả đo hay log train)"; fi
rm -rf .pull .res.tgz
stty echo 2>/dev/null

"@
}
[IO.File]::WriteAllText($Remote, ($Script -replace "`r`n", "`n") + "exit`n", (New-Object Text.UTF8Encoding $false))
if ($BuildOnly) { Write-Host "Chỉ tạo $Remote"; exit 0 }

Write-Host "Kết nối ${HostAlias}: gõ mật khẩu khi được hỏi, rồi chờ (màn hình đứng yên là bình thường)..."
cmd /c "ssh $HostAlias < `"$Remote`" > `"$Out`""
if ($Pull -or $PullCkpt -or $PullFigs) {
    & $Py (Join-Path $PSScriptRoot "pull_decode.py") $Out $Dst
    if ($LASTEXITCODE -eq 0) {
        if ($PullCkpt -or $PullFigs) { Remove-Item $Out -Force }   # file base64 tạm ~750 MB, không cần giữ
        Write-Host ">>> ĐÃ KÉO XONG về $Dst" -ForegroundColor Green
    } else {
        $tail = Get-Content $Out -Tail 5 -Encoding UTF8
        Write-Host ">>> KÉO LỖI. 5 dòng cuối đầu ra ssh ($Out):" -ForegroundColor Red
        $tail | ForEach-Object { Write-Host $_ }
        exit 1
    }
    exit 0
}
$Text = Get-Content $Out -Raw -Encoding UTF8
if ($null -eq $Text) { $Text = "" }
$Text = $Text -replace "`r", ""
$Text -split "`n" | Where-Object { $_ -match "^== checkpoint" } | ForEach-Object { Write-Host $_ }
if ($Text -match "LC_UNPACK_OK" -and $Text -match "LC_SENT") {
    Write-Host ">>> ĐÃ GỬI XONG. Trên server: bash ~/splatad_paper/lanecheck/lc.sh test" -ForegroundColor Green
} else {
    Write-Host ">>> GỬI LỖI. Xem $Out" -ForegroundColor Red
    exit 1
}
