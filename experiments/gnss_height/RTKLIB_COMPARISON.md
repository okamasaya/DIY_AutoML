# RTKLIBとCLASLIBで高さ方向を比較する

高須知二さんの公式RTKLIBをGPSコード単独測位の比較基準に使った。内閣府のCLASLIBに付属する2019年8月27日の観測・放送暦・L6を使い、同じ時間帯をCLASLIBのPPP-RTKでも処理した。国土地理院が公開する「つくば3」（局番号960627、RINEX名0627）の同日の日座標（F5.1、ITRF2020）を共通の参照にした。 [高須さんのRTKLIB](https://github.com/tomojitakasu/RTKLIB) · [内閣府のCLASLIB](https://qzss.go.jp/technical/dod/clas/clas_test-library.html) · [国土地理院の局番号の資料](https://terras.gsi.go.jp/geo_info/information/information_20140609.html) · [GEONET F5.1（出典 国土地理院）](https://doi.org/10.57499/GSI_GNSS_2026_001)

## GPSコード単独測位

GPSTの16:00:20〜16:59:59を1秒間隔で処理した。GPS L1、仰角マスク15°、放送暦を共通とし、電離圏の放送補正とSaastamoinen対流圏補正だけを切り替えた。各条件の解に使用したGPS衛星IDをステータス出力から照合し、全3,580時点で同じ衛星集合だった。ECEFの位置差を `uc_automail.physics` で基準点原点のENUに変換した。 [RTKLIBの設定項目](https://github.com/tomojitakasu/RTKLIB/blob/v2.4.3-b34/src/options.c)

| RTKLIBの大気補正 | Up平均誤差 | Up RMSE | 上下の絶対誤差P95 |
| --- | ---: | ---: | ---: |
| なし | +9.41 m | 9.72 m | 12.74 m |
| 電離圏のみ | +6.76 m | 7.09 m | 9.70 m |
| 対流圏のみ | +3.40 m | 3.62 m | 4.90 m |
| 両方 | +0.71 m | 1.21 m | 2.03 m |

この局・時間帯では、対流圏補正を入れた場合にUp RMSEが大きく下がった。両方を適用した後も平均+0.71 mの差が残り、水平RMSEは0.80 mだった。

図の縦の点線は、16:14:23 GPSTにGPS衛星G16が測位に加わった時刻。前後30秒のUp誤差の中央値は、大気補正なしで+4.52 mから+13.25 m、両補正ありで−1.58 mから+1.35 mに動いた。この差には、衛星の採用に伴う配置の変化と測距誤差の両方の影響が含まれ得る。

## 同時刻のCLASLIB

CLASLIBの同梱 `static.conf` を使用し、設定にあるGPS・Galileo・QZSSと搬送波、L6補強情報で固定点を処理した。全3,580時点に解があり、最初の5時点がFLOAT、その後3,575時点がFIX。最初のFIXは16:00:25 GPSTで、最初の観測から5秒だった。FIX時刻に対応するRTKLIBのコード解も同じ3,575時点で集計した。 [使用したCLASLIBのコードと設定](https://github.com/QZSS-Strategy-Office/claslib/tree/b14610f9889044bbcea28ab8bcae65e2191e70f8/util/rnx2rtkp)

| 同じFIX時刻での比較 | Up平均誤差 | Up RMSE | 上下の絶対誤差P95 |
| --- | ---: | ---: | ---: |
| RTKLIBのGPSコード、電離圏・対流圏補正あり | +0.71 m | 1.21 m | 2.03 m |
| CLASLIBのPPP-RTK | +4.25 cm | 4.29 cm | 5.23 cm |

![RTKLIBとCLASLIBのUp誤差を同時刻で比較した図](rtklib-up.png)

CLASLIBのFIX後のUp標準偏差は0.52 cmだった。平均差の4.25 cmを含めた結果がRMSE 4.29 cm。座標差は同日の日座標に対する値で、日座標の処理で使われた受信機観測と一部を共有し得る。比較では解出力のECEFをそのまま使い、CLASLIBの設定とGEONETの座標基準・基準時点の差は個別に評価していない。コード解からの改善には、搬送波、補強情報、使用衛星系、時系列推定が含まれる。 [CLAS座標と基準時点](https://qzss.go.jp/technical/dod/clas/epoch_211118.html) · [CLASの精度仕様と利用条件](https://qzss.go.jp/technical/system/l6.html)

## 再実行

[公開サンプルの取得元](README.md#実測データでの比較)から観測・航法暦・L6を用意する。以下はWindowsでの取得と実行例。公開のGEONET日座標ページでは「F5.1」「960627」「2019」を選ぶ。配布ツールと補助データは実験フォルダーに保存した。 [GEONETの日座標ダウンロード](https://terras.gsi.go.jp/pos_main.php) · [固定したRTKLIB実行ファイル](https://github.com/tomojitakasu/RTKLIB_bin/blob/78a288546ce50aae62a170b31426bca0cf2c57b1/bin/rnx2rtkp.exe)

```powershell
$root = 'runs/gnss-height'
$sample = "$root/claslib-sample"
$rtk = "$root/rtklib"
$clas = "$root/claslib-tool"
New-Item -ItemType Directory -Path $sample,$rtk,$clas -Force | Out-Null
$sampleBase = 'https://raw.githubusercontent.com/QZSS-Strategy-Office/claslib/23cfd363a2db6d8d8144e292c82e9d97ca2d3015/data'
foreach ($file in @('0627239Q.obs','sept_2019239.nav','2019239Q.l6','clas_grid.def','clas_grid.blq','igu00p01.erp','igs14_L5copy.atx','isb.tbl','l2csft.tbl')) {
    curl.exe --fail --location --output "$sample/$file" "$sampleBase/$file"
    if ($LASTEXITCODE -ne 0) { throw "Sample download failed for $file" }
}
$rtkUrl = 'https://raw.githubusercontent.com/tomojitakasu/RTKLIB_bin/78a288546ce50aae62a170b31426bca0cf2c57b1/bin/rnx2rtkp.exe'
curl.exe --fail --location --output "$rtk/rnx2rtkp.exe" $rtkUrl
if ($LASTEXITCODE -ne 0) { throw 'RTKLIB download failed' }
$clasBase = 'https://raw.githubusercontent.com/QZSS-Strategy-Office/claslib/b14610f9889044bbcea28ab8bcae65e2191e70f8/util/rnx2rtkp'
foreach ($file in @('rnx2rtkp.exe','static.conf')) {
    curl.exe --fail --location --output "$clas/main-$file" "$clasBase/$file"
    if ($LASTEXITCODE -ne 0) { throw "CLASLIB download failed for $file" }
}
$cookie = "$root/geonet-download.cookies"
$landing = "$root/geonet-download-page.html"
$reference = "$root/geonet-960627-f51-2019.pos"
curl.exe --fail --location --cookie-jar $cookie --data 'sol=F5.1&observation_cd=960627&YEAR=2019' 'https://terras.gsi.go.jp/pos_download.php' --output $landing
if ($LASTEXITCODE -ne 0 -or -not (Select-String -LiteralPath $landing -Pattern "unt/file_download.php'>960627.19.pos" -Quiet)) {
    throw 'The GEONET download page did not confirm the requested site and year'
}
curl.exe --fail --location --cookie $cookie 'https://terras.gsi.go.jp/unt/file_download.php' --output $reference
if ($LASTEXITCODE -ne 0) { throw 'GEONET position download failed' }
$env:PYTHONPATH = (Resolve-Path src).Path
python experiments/gnss_height/rtklib_reference.py `
    --rtklib "$rtk/rnx2rtkp.exe" --observations "$sample/0627239Q.obs" `
    --navigation "$sample/sept_2019239.nav" --reference $reference `
    --claslib "$clas/main-rnx2rtkp.exe" --clas-config "$clas/main-static.conf" `
    --l6 "$sample/2019239Q.l6" --output-dir "$root/rtklib-claslib"
```

スクリプトはRTKLIBの位置解と衛星ID、CLASLIBの位置解と品質フラグ、各時刻のENU誤差CSV、集計、図を保存する。[集計JSON](rtklib-results.json) に入力のSHA-256を収録した。位置や衛星時計から擬似距離を組み立てるUC_AutoMaiL側の独自処理は、今回得たRTKLIBの結果を照合基準にする。
