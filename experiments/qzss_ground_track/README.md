# みちびき2号機の8の字軌道

みちびき2号機（QZS-2、SP3の衛星IDは `J02`）を、2025年1月5〜6日の公開確定軌道で検証した。傾いた軌道を自転する地球に投影すると、円軌道でも8の字になる。準天頂軌道では地球の中心が楕円の焦点にあり、遠地点を北側に置く。衛星は遠地点付近でゆっくり進み、北半球側の輪が小さくなり、滞在時間は長くなる。 [内閣府の準天頂軌道の解説](https://qzss.go.jp/overview/services/tech01_orbit.html) · [衛星一覧](https://qzss.go.jp/technical/satellites/index.html)

![QZFと傾斜した円・楕円モデルの地上軌跡、地心距離と位置誤差](ground-track.png)

## 確定軌道で見えた形

内閣府の最終暦QZFを15分間隔で2日分、計192点取得した。最初の2時間で合わせた二体モデルは長半径42,163 km、傾斜角40.25°、離心率0.07515。楕円の幾何学的中心と地心との距離は `a × e` で約3,168 kmで、遠地点の地心緯度は北緯約40.25°だった。確定軌道の地心距離は38,994〜45,331 kmの範囲を動いた。各モデルと確定軌道を同じ時刻から恒星日1日分取り、緯度の符号が変わる時刻を15分間の線形補間で求めた。 [内閣府の最終暦の説明](https://sys.qzss.go.jp/dod/archives/pnt_detail/finalp.html)

| 1恒星日の滞在時間 | 北半球 | 南半球 |
| --- | ---: | ---: |
| 内閣府QZF | 13時間07分 | 10時間49分 |
| 傾斜した円軌道 | 11時間58分 | 11時間58分 |
| 二体の楕円軌道 | 13時間07分 | 10時間49分 |

日本付近で高く見える時間は観測地点によって変わる。この表は衛星の地心緯度で南北を分けた結果。

## 同じ時刻の位置誤差

1月5日00:00〜02:00の確定軌道9点を使い、二体モデルと地球の扁平性の主要項（J2）を加えたモデルの初期位置・速度を別々に最小二乗で合わせた。円の対照は、二体モデルの02:00時点の軌道面と衛星方向をそろえ、地球自転と同じ周期の円に置いた。以後の183点は初期化から外し、追加観測による更新をせずに伝播した。比較はJGSの地球固定座標での3次元距離。座標変換は初期化終了時に軸をそろえた一定角速度の自転近似。極運動・歳差章動、月や太陽の摂動、放射圧は省略した。 [地球のGM](https://ssd.jpl.nasa.gov/astro_par.html) · [地球自転とJ2の定数](https://iers-conventions.obspm.fr/content/tn36.pdf)

| モデル | 183点の3次元RMSE | 24時間先の位置差 |
| --- | ---: | ---: |
| 傾斜した円軌道 | 7,546 km | 1,623 km |
| 二体の楕円軌道 | 12.71 km | 11.66 km |
| 楕円軌道＋地球J2 | 4.49 km | 3.79 km |

地上軌跡の図では二体モデルが確定軌道に重なる一方、3次元座標では24時間先に11.66 kmの差がある。J2を加えるとこの試験区間の差は小さくなったが、残差に対する他の外力、初期値と座標変換の寄与は未分離。誤差は確定軌道に対する値で、噴射や推進剤の使用量に帰属させていない。

参照の照合にはスイスのCODEが公開する最終暦を使った。QZFのJGS（当時はITRF2020に準拠）とCODEのIGS20を座標変換なしで比較し、QZSとGPSの同じ公称時刻97点で位置差のRMSは0.234 m、最大0.419 mだった。これは異なる機関の後処理製品間の差で、共通の計測網やモデルの影響を含み得る。 [座標系JGSの定義](https://qzss.go.jp/en/technical/dod/pnt/coordinate-system.html) · [QZS時刻の定義、§5.1](https://qzss.go.jp/en/technical/download/pdf/ps-is-qzss/is-qzss-pnt-004.pdf) · [CODE最終軌道のアーカイブ](https://code.aiub.unibe.ch/s3_script/aiub_s3_bucket_listing.php?path=CODE_MGEX%2FCODE%2F2025)

## 再実行

リポジトリ直下で既存の開発用Python環境を使う。QZFの取得条件とSP3の位置レコードは公開仕様に従う。 [内閣府の取得API](https://sys.qzss.go.jp/dod/api.html) · [公開データの免責条項](https://sys.qzss.go.jp/dod/api/agree.html) · [IGSのSP3形式仕様](https://files.igs.org/pub/data/format/sp3d.pdf)

```powershell
$data = 'runs/qzss-ground-track'
New-Item -ItemType Directory -Path $data -Force | Out-Null
foreach ($file in @('qzf23480.sp3', 'qzf23481.sp3')) {
    curl.exe --fail --location --output "$data/$file" "https://sys.qzss.go.jp/dod/api/get/final-sp3?id=$file"
    if ($LASTEXITCODE -ne 0) { throw "Download failed for $file" }
}
$file = 'COD0MGXFIN_20250050000_01D_05M_ORB.SP3.gz'
curl.exe --fail --location --output "$data/$file" "https://download.aiub.unibe.ch/CODE_MGEX/CODE/2025/$file"
if ($LASTEXITCODE -ne 0) { throw "Download failed for $file" }
python experiments/qzss_ground_track/run.py --data-dir $data --output-dir $data
```

[保存済みの集計](results.json) から入力ファイルのSHA-256、初期化区間、保留誤差を確認できる。再計算時は時点別の誤差CSVと比較図も出力する。
