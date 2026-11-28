# 初代はやぶさのイトカワ接近軌道と推進剤の試算

2005年11月11日の降下リハーサルから、17:52〜18:28 UTCの36分を比較した。NASA PDSで公開された `hay_osbj_050911_051118_v1n.bsp` と、JAXA DARTSで公開された最適化済みのLIDAR CDRを、それぞれイトカワ中心の慣性座標 J2000 に変換した。SPKは画像やLIDARからの再構成で、LIDAR CDRも同じ観測系を含む。2製品の差は再構成を切り替えた場合の感度として扱った。 [NASA PDSのSPICEデータ](https://pds.nasa.gov/ds-view/pds/viewProfile.jsp?dsid=HAY-A-SPICE-6-V1.0) · [SPICEの整備記録](https://naif.jpl.nasa.gov/pub/naif/pds/data/hay-a-spice-6-v1.0/haysp_1000/document/hayspice.htm) · [JAXAのLIDAR CDR](https://darts.isas.jaxa.jp/en/datasets/hay-a-lidar-3-haylidar-v2.0)

Abeらの論文は11月11日のより長い降下で噴射記録を報告している。論文記載の終了時刻19:35:49 UTCでは、論文の中心距離825 mに対して、公開SPKで約1,130 m、CDRで約1,101 mだった。対応関係に未解決の差があるため、両公開製品の位置差が約5 mに収まった前半を採用した。論文の噴射回数は、区間別の実使用量を照合するには時刻対応の確認が必要になる。 [Abeらの降下・重力計測](https://da.lib.kobe-u.ac.jp/da/kernel/90001254/90001254.pdf)

## 3次元比較の方法

- 12分の初期化に続く36分を60秒刻み37点で比較した。位置の観測分散は各軸1 m²と仮定し、`uc_al.extended_kalman_filter` で位置、速度、外力モデルで説明しきれない加速度の9成分を推定した。前向きフィルタの出力に固定区間平滑化を適用した。CDRの37点は測定時刻から補間し、使用範囲での元データの最大間隔は32秒だった。
- 外力モデルはイトカワの重力、太陽放射圧、太陽重力の差分。イトカワの `GM` は2.39 m³/s²とした。自転する一様密度楕円体（半軸267.5・147・104.5 m）の四重極項を加えた。太陽放射圧は太陽と反対向きに1.3303×10⁻⁷ m/s²と置いた。自転姿勢と太陽方向にSPICEを使った。 [イトカワの質量・形状と放射圧の見積もり](https://da.lib.kobe-u.ac.jp/da/kernel/90001254/90001254.pdf) · [JAXAの放射圧解説](https://www.isas.jaxa.jp/e/snews/2005/1025.shtml)
- 公開軌道側の等価 `Δv` は、推定した残差加速度の大きさを時間積分して求めた。重力などのモデル誤差もこの残差に入る。平滑化で短い噴射を解像できる範囲は限られるため、燃料タンクの使用量の検証には時刻付きの噴射・姿勢データが必要になる。
- 弾道基準は、同じ始終点・所要時間・始終速度を境界条件とし、開始と終了の2回だけ速度補正を許した。外力で漂う中央区間を、開始速度を変えながら数値積分して、到達位置を合わせた。化学推進剤への換算は機体質量475 kgを仮定し、公表の公称比推力290秒でロケット方程式を使った。換算値は燃料と酸化剤を合わせた推進剤相当質量で、姿勢制御用の消費や短パルスの実効比推力には個別の計測が要る。 [はやぶさ推進系の公表仕様](https://electricrocket.org/IEPC/010.pdf) · [到着後の化学推進運用](https://www.isas.jaxa.jp/e/snews/2005/0829.shtml)

## 結果

| 入力軌道 | 弾道基準の `Δv` | 公開軌道の残差 `Δv` | 基準の推進剤相当量 | 公開軌道の推進剤相当量 |
| --- | ---: | ---: | ---: | ---: |
| NASA SPK | 0.360 mm/s | 0.360 mm/s | 0.060 g | 0.060 g |
| JAXA LIDAR CDR | 0.821 mm/s | 0.821 mm/s | 0.137 g | 0.137 g |

NASA SPKから求めた中心距離は1,406 mから1,316 mに下がった。推定軌道と弾道基準の最大3次元差は約0.10 m。同じ始点・始速度で速度補正せずに進めると、36分後の位置は約0.39 mずれた。二つの公開再構成の位置差は中央値5.14 mで、推進剤相当量は約2.3倍違った。SPK内で重力を点質量に換えると公開軌道側は約0.062 g、残差加速度の変化のばらつきを4分の1または4倍にすると約0.059〜0.068 gだった。公開再構成を切り替える影響が、同じ再構成内で経路を切り替える影響を上回った。

NASA SPKを基準にした計画を固定し、フィルタの開始状態共分散、`GM` の標準偏差0.12 m³/s²、放射圧の倍率0.7〜1.3を使って2,000回の無修正飛行を計算した。到達位置のずれの95パーセンタイルは約9.05 m、最小中心距離の5パーセンタイルは約1,310.09 m。仮に中心から1,250 mを下限とすれば約60.09 mの余裕がある。ここでの下限は計算例であり、中心距離を使ったもの。地形との離隔、姿勢、時刻境界の差、公開再構成間の系統差はそれぞれ追加の情報で評価する。 [集計JSON](results.json)

Deep Discovererでは速度に依存する抵抗を、はやぶさでは重力・放射圧と速度補正を同じ出発点・到達点で比較した。UC_AutoMaiLの位置・速度推定を使い、各分野の力学と消費モデルで経路・消費・余裕を計算する構成にすると、両方を同じ枠組みで評価できる。

## 再実行

リポジトリ直下でUC_AutoMaiLの依存関係を導入したPythonを使う。SPICEを読むために `spiceypy==8.4.0` を実験用フォルダーへ導入する。出力には入力ファイルのSHA-256、条件別集計、37点の位置と残差加速度、軌道グラフが残る。

```powershell
$python = '.\.venv\Scripts\python.exe'
$root = 'runs/hayabusa-itokawa'
$kernels = "$root/kernels"
New-Item -ItemType Directory -Path $kernels -Force | Out-Null
& $python -m pip install --no-deps --target "$root/deps" spiceypy==8.4.0
$naif = 'https://naif.jpl.nasa.gov/pub/naif/pds/data/hay-a-spice-6-v1.0/haysp_1000/data'
foreach ($file in @('lsk/naif0009.tls','pck/itokawa_gaskell_n3.tpc','fk/itokawa_fixed.tf','spk/sb_25143_140.bsp','spk/hay_osbj_050911_051118_v1n.bsp')) {
    $name = $file.Split('/')[-1]
    curl.exe --fail --location --output "$kernels/$name" "$naif/$file"
    if ($LASTEXITCODE -ne 0) { throw "Download failed for $name" }
}
$cdr = 'cdr_opt_20051029_20051118.tab'
curl.exe --fail --location --output "$kernels/$cdr" "https://data.darts.isas.jaxa.jp/pub/pds3/hay-a-lidar-3-haylidar-v2.0/data/cdr/$cdr"
if ($LASTEXITCODE -ne 0) { throw "Download failed for $cdr" }
$env:PYTHONPATH = @((Resolve-Path src).Path, (Resolve-Path "$root/deps").Path) -join [IO.Path]::PathSeparator
& $python -X utf8 experiments/hayabusa_itokawa/compare.py --input $kernels --output "$root/check"
```
