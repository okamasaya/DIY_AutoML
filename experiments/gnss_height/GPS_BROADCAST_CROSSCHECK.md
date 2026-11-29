# GPSの測距再構築をRTKLIBと照合する

2019年8月27日のCLASLIBサンプルから、つくば3のGPS L1コード観測（`C1C`）とGPS LNAV放送暦をPythonで読み、`uc_automail.physics.solve_pseudoranges` に渡した。測位の初期値はRINEXの概略座標で、公表参照座標とRTKLIBの出力は解が出た後の照合に使った。 [公開観測データ](https://github.com/QZSS-Strategy-Office/claslib/tree/23cfd363a2db6d8d8144e292c82e9d97ca2d3015/data) · [RINEX 3仕様](https://files.igs.org/pub/data/format/rinex303.pdf) · [GEONET F5.1（出典 国土地理院）](https://doi.org/10.57499/GSI_GNSS_2026_001)

## 再構築した測距モデル

1. 観測時刻（GPST）に近い健康な放送暦を使用する。照合先と条件を揃えるため、まず最も近い `Toe` のレコードを選び、その衛星の健康フラグと時刻差を確認する。過去データの後処理を対象とし、航法暦の受信時刻に基づく選択は次の検証課題。
2. コード擬似距離と衛星時計の多項式から送信時刻を求める。ケプラー方程式と放送暦の摂動補正で衛星位置を計算し、伝搬中の地球自転を反映して受信時刻のECEFに変換する。
3. 受信機時計を推定する際の測距モデルは「幾何距離＋受信機時計−衛星時計＋L1群遅延＋電離圏遅延＋対流圏遅延」。時計項はメートル換算し、衛星時計に相対論補正を含める。仰角が15°以上の衛星を採用し、衛星精度情報（URA）と仰角、大気補正の有無から測距の重みを設定する。補正と重みは一度求めた受信機位置で再計算した。

この航法RINEXにはGPSの電離圏係数 `GPSA/GPSB` がない。RTKLIBとの照合では `--allow-rtklib-ionosphere-fallback` を指定し、同じ既定係数を使った。別の航法RINEXから係数のみを読み込む比較も実行した。 [GPS放送暦・時計・群遅延の仕様](https://www.gps.gov/sites/default/files/2025-07/IS-GPS-200N.pdf) · [ESAの伝搬中の地球自転の解説](https://gssc.esa.int/navipedia/index.php/Satellite_Coordinates_Computation) · [RTKLIBの電離圏・対流圏モデル](https://github.com/tomojitakasu/RTKLIB/blob/v2.4.3-b34/src/rtkcmn.c) · [RTKLIBの測距の重み](https://github.com/tomojitakasu/RTKLIB/blob/v2.4.3-b34/src/pntpos.c)

## 照合結果

GPS L1、仰角マスク15°、16:00:20〜16:59:59 GPSTの3,580時点を対象にした。各時点で衛星を選んだ結果はRTKLIBのGPS衛星IDとすべて一致した。16:14:23にG16が加わる時刻も一致した。以下のUpは、同じGEONET日座標を原点にしたENUの上下成分。

| 大気補正 | UC_AutoMaiLのUp RMSE（対GEONET） | RTKLIBとUC_AutoMaiLのUp差 RMSE | 最大の絶対Up差 |
| --- | ---: | ---: | ---: |
| なし | 9.724 m | 0.063 mm | 0.133 mm |
| 電離圏のみ | 7.086 m | 0.064 mm | 0.136 mm |
| 対流圏のみ | 3.619 m | 0.064 mm | 0.144 mm |
| 両方 | 1.208 m | 0.065 mm | 0.138 mm |

両補正ありで、衛星別の測距残差は24,217組を照合し、RTKLIBのステータス出力とのRMSE差は0.029 mm。RTKLIBの出力欄は0.1 mm刻みなので、解の照合は出力の刻みと同程度に収まった。測位精度の指標はGEONETとの比較で、両補正後もUpで約1.21 m。CLASLIBの搬送波測位との比較は別の実験で追える。 [RTKLIBとCLASLIBの実測比較](RTKLIB_COMPARISON.md)

## 同日の電離圏係数を入れた比較

BKGで公開されている2019年8月27日のHERT局のGPS航法ファイル（RINEX 2.11）から、`ION ALPHA` と `ION BETA` の1組を読み込んだ。CLASLIBサンプルの衛星軌道・時計はそのまま使い、電離圏係数だけを置き換えた。係数は既定値と異なったが、つくばの観測は日本の深夜帯で、Klobucharモデルは全24,217組で鉛直遅延5 nsの夜間分岐に入った。仰角による斜め方向への写像を含め、測距補正と位置解のCSVが既定値の場合と一致した。この時間帯からは昼間の係数差の影響を評価できない。 [BKG HERTの同日GPS航法ファイル](https://igs.bkg.bund.de/root_ftp/IGS/obs/2019/239/hert2390.19n.Z) · [ESAのKlobuchar式](https://gssc.esa.int/navipedia/index.php/Klobuchar_Ionospheric_Model) · [HERT係数での集計](gps-broadcast-hert-results.json)

## 再実行

[RTKLIBの基準実験](RTKLIB_COMPARISON.md#再実行)で観測、航法暦、GEONET座標、RTKLIBの位置解・ステータスを保存した後、リポジトリ直下で実行する。今回の読取りは使用したRINEX 3形式のGPS L1コードとGPS LNAVを対象とする。

```powershell
$root = 'runs/gnss-height'
$env:PYTHONPATH = (Resolve-Path src).Path
python experiments/gnss_height/gps_broadcast_crosscheck.py `
    --observations "$root/claslib-sample/0627239Q.obs" `
    --navigation "$root/claslib-sample/sept_2019239.nav" `
    --reference "$root/geonet-960627-f51-2019.pos" `
    --rtklib-directory "$root/rtklib-claslib" `
    --output-dir "$root/gps-broadcast" --allow-rtklib-ionosphere-fallback
```

[集計JSON](gps-broadcast-results.json)に入力のSHA-256と比較結果を保存した。再実行では、時刻ごとの推定位置・時計・VDOPと、両補正条件での衛星ごとの送信時刻差、衛星位置、各補正、測距残差をCSVに出力する。RTKLIBの入力パスがヘッダーに入るため、別のパスで基準実験を作り直すと位置解ファイルのSHA-256が変わり得る。

HERT係数の比較では、同日の `hert2390.19n.Z` を `gzip -dk` などで展開する（圧縮ファイルのSHA-256は `1cbd33b195271f6eddef73092fe261e76df5db63b3b26caa4c0cba4587d434a2`）。上の引数 `--allow-rtklib-ionosphere-fallback` を `--ionosphere-navigation "$root/gps-broadcast/hert2390.19n"` に替え、出力先を `"$root/gps-broadcast-hert"` とする。
