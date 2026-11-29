# 低軌道の飛跡データ取得確認

高度200〜500 kmの候補として、JAXAの「つばめ」（SLATS）とESAのSwarm-Aを確認した。2017年12月23日打ち上げの「つばめ」は2019年に7つの高度で軌道を保持し、216.8 kmでは38日間、167.4 kmでは7日間運用した。高度167.4 kmではイオンエンジンとガスジェットを併用した。 [JAXAの運用実績](https://www.jaxa.jp/press/2019/12/20191224a_j.html) · [JAXAの終了審査資料、軌道高度の推移](https://www.mext.go.jp/kaigisiryo/content/000034536.pdf)

「つばめ」のTLEを使った高度保持と5日回帰の結果は [JAXAの論文と公開TLEの照合](LITERATURE_COMPARISON.md) にある。

## 取得したデータ

| 衛星 | 入力と試したこと | 得られたもの |
| --- | --- | --- |
| つばめ（SLATS、NORAD 43066） | IAU CPS SatCheckerが公開するSpace-Track由来の過去TLE。2018年4月1日〜2019年10月1日の2,205件を取得 | 同じ時刻の重複を整理した軌道要素1,606時点。216.8 km付近の1セットからSGP4で1分間隔の90分、計91点の位置と速度を復元 |
| Swarm-A（SP3の衛星ID `L47`） | ESA / TU DelftのGPS観測由来の精密軌道 `SP3ACOM_2_` を1日分取得 | 2022年1月2日（GPS時刻）の10秒間隔8,640点。地球固定座標の位置・速度を読めた。座標から求めたWGS84楕円体高は427.7〜457.2 km |

[IAU CPSのTLE API仕様](https://satchecker.readthedocs.io/en/latest/tools_data_access.html) · [ESA / TU DelftのSwarm精密軌道仕様](https://swarm-disc.github.io/product-catalogue-tools/SW_SP3xCOM_2_.html)

つばめの平均軌道高度はSGP4が使う平均長半径から地球の赤道半径を引いた値。例として2018年4月1日は約392.0 km、2019年4月25日は271.44 km、2019年8月20日は216.83 km、同年9月29日は167.35 km。JAXAの運用報告と高度帯が対応する。1分間隔の飛跡は同じTLEから伝播した計算値で、位置・速度の独立した精度検証に使えるJAXAの連続軌道は未取得。 [JAXAの高度の定義と運用記録](https://www.mext.go.jp/kaigisiryo/content/000034536.pdf) · [SGP4の実装と座標の説明](https://pypi.org/project/sgp4/2.25/)

Swarm-AのSP3は地球固定座標（IGb14）とGPS時刻。位置はkm、速度はSP3のdm/sをkm/sに換算した。表の高度はWGS84楕円体面からの高さで、つばめの平均軌道高度とは定義が異なる。200 km台での精密軌道候補には、ESAのGOCE Level 2 `SST_PSO_2` がある。配布ページではダウンロード時にESAアカウントでのサインインが必要。 [SP3形式仕様](https://files.igs.org/pub/data/format/sp3d.pdf) · [GOCE Level 2の製品仕様](https://eocat.esa.int/eo-catalogue/collections/GOCE_Level_2?httpAccept=text%2Fhtml) · [ESAの配布ページ](https://goce-ds.eo.esa.int/oads/access/)

## 再実行

リポジトリ直下で、既存のPython環境から実行する。SGP4はこの実験用のディレクトリへ導入する。

```powershell
$data = 'runs/vleo-data-check'
New-Item -ItemType Directory -Path $data -Force | Out-Null
$satChecker = 'https://satchecker.cps.iau.org/tools/get-tle-data/'
curl.exe --fail --location --output "$data/slats-2018-2019.json" "${satChecker}?id=43066&id_type=catalog&start_date_jd=2458209.5&end_date_jd=2458759.5"
if ($LASTEXITCODE -ne 0) { throw 'Could not download the SLATS TLE archive' }
$file = 'SW_OPER_SP3ACOM_2__20220101T235942_20220102T235942_0201.ZIP'
$archivePath = [uri]::EscapeDataString("swarm/Level2daily/Latest_baselines/POD/RD/Sat_A/$file")
curl.exe --fail --location --output "$data/$file" "https://swarm-diss.eo.esa.int/?do=download&file=$archivePath"
if ($LASTEXITCODE -ne 0) { throw 'Could not download the Swarm-A precise orbit' }
python -m pip install --no-deps --target "$data/deps" sgp4==2.25
if ($LASTEXITCODE -ne 0) { throw 'Could not install SGP4 for the experiment' }
$env:PYTHONPATH = (Resolve-Path "$data/deps").Path
python experiments/vleo_data_check/run.py --data-dir $data --output-dir $data
```

[保存済みの集計](results.json) に入力のSHA-256と位置・速度の件数を収録した。再実行すると、つばめの平均軌道高度・飛跡サンプルと、Swarm-Aの1日分の位置・速度のCSVが生成される。
