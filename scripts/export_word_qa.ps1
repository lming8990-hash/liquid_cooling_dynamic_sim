param(
    [Parameter(Mandatory = $true)]
    [string]$QaDir
)

$ErrorActionPreference = 'Stop'
$statusPath = Join-Path $QaDir 'word_export_status.json'
$status = [ordered]@{
    state = 'starting'
    started_at = (Get-Date).ToString('o')
    current = $null
    results = @()
    error = $null
}
$status | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $statusPath -Encoding UTF8

$word = $null
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $status.state = 'running'
    $status | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $statusPath -Encoding UTF8

    foreach ($name in @('program', 'form')) {
        $status.current = $name
        $status | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $statusPath -Encoding UTF8
        $doc = $null
        try {
            $inputPath = Join-Path $QaDir ($name + '.docx')
            $outputPath = Join-Path $QaDir ($name + '.pdf')
            $doc = $word.Documents.Open($inputPath, $false, $true)
            $pageCount = $doc.ComputeStatistics(2)
            $doc.ExportAsFixedFormat($outputPath, 17)
            $status.results += [ordered]@{
                document = $name
                pages = $pageCount
                pdf_bytes = (Get-Item -LiteralPath $outputPath).Length
            }
        }
        finally {
            if ($null -ne $doc) {
                $doc.Close($false)
                [void][Runtime.InteropServices.Marshal]::ReleaseComObject($doc)
            }
        }
    }

    $status.state = 'complete'
    $status.current = $null
}
catch {
    $status.state = 'failed'
    $status.error = $_.Exception.Message
}
finally {
    if ($null -ne $word) {
        $word.Quit()
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($word)
    }
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
    $status.finished_at = (Get-Date).ToString('o')
    $status | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $statusPath -Encoding UTF8
}
