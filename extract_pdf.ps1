# 使用 PowerShell 尝试读取 PDF
$pdfPath = "D:\Light-ColPali\Light Colpali.pdf"

# 尝试使用 Adobe Acrobat COM 对象
try {
    $AcrobatApp = New-Object -ComObject AcroExch.App
    $AVDoc = $AcrobatApp.OpenDocument($pdfPath, $null)
    
    if ($AVDoc) {
        $PDDoc = $AVDoc.GetPDDoc
        $numPages = $PDDoc.GetNumPages
        
        Write-Host "PDF 总页数：$numPages"
        
        for ($i = 0; $i -lt [Math]::Min(8, $numPages); $i++) {
            Write-Host "`n========== 第 $($i+1) 页 =========="
            # 注意：PowerShell COM 对象提取文本有限制
            Write-Host "第 $($i+1) 页内容（部分）"
        }
        
        $AVDoc.Close($false)
        $AcrobatApp.Exit
    } else {
        Write-Host "无法使用 Adobe Acrobat 打开 PDF"
    }
} catch {
    Write-Host "PowerShell COM 方法失败：$_"
    Write-Host "建议使用其他方法读取 PDF"
}
