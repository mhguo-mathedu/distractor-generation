# PyTorch 2.5.1 + CUDA 11.8（国内镜像）安装脚本
# 用法: powershell -ExecutionPolicy Bypass -File install_pytorch_cn.ps1

$Python = "D:/anaconda3/envs/nlp_env/python.exe"
$WheelDir = "$PSScriptRoot/wheels"
$AliyunCu118 = "https://mirrors.aliyun.com/pytorch-wheels/cu118"
$PypiMirror = "https://mirrors.aliyun.com/pypi/simple/"

New-Item -ItemType Directory -Force -Path $WheelDir | Out-Null

$wheels = @(
    @{
        Name = "torch-2.5.1+cu118-cp310-cp310-win_amd64.whl"
        Url  = "$AliyunCu118/torch-2.5.1%2Bcu118-cp310-cp310-win_amd64.whl"
    },
    @{
        Name = "torchvision-0.20.1+cu118-cp310-cp310-win_amd64.whl"
        Url  = "$AliyunCu118/torchvision-0.20.1%2Bcu118-cp310-cp310-win_amd64.whl"
    },
    @{
        Name = "torchaudio-2.5.1+cu118-cp310-cp310-win_amd64.whl"
        Url  = "$AliyunCu118/torchaudio-2.5.1%2Bcu118-cp310-cp310-win_amd64.whl"
    }
)

foreach ($w in $wheels) {
    $path = Join-Path $WheelDir $w.Name
    if ((Test-Path $path) -and ((Get-Item $path).Length -gt 1MB)) {
        Write-Host "已存在: $($w.Name)"
        continue
    }
    Write-Host "下载: $($w.Name)"
    curl.exe -L -C - --retry 20 --retry-delay 10 --retry-all-errors -o $path $w.Url
    if ($LASTEXITCODE -ne 0) { throw "下载失败: $($w.Name)" }
}

Write-Host "安装 PyTorch（本地 wheel）..."
& $Python -m pip uninstall -y torch torchvision torchaudio 2>$null
& $Python -m pip install `
    (Join-Path $WheelDir "torch-2.5.1+cu118-cp310-cp310-win_amd64.whl") `
    (Join-Path $WheelDir "torchvision-0.20.1+cu118-cp310-cp310-win_amd64.whl") `
    (Join-Path $WheelDir "torchaudio-2.5.1+cu118-cp310-cp310-win_amd64.whl")

Write-Host "安装 transformers 等（阿里云 PyPI）..."
& $Python -m pip install transformers==4.45.2 datasets accelerate evaluate -i $PypiMirror --trusted-host mirrors.aliyun.com

Write-Host "验证..."
& $Python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
