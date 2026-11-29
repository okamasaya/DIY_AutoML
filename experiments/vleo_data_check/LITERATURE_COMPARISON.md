# 「つばめ」の軌道をJAXAの運用成果と照合する

今村俊介ほかの「超低高度衛星技術試験機『つばめ』（SLATS）の姿勢軌道制御成果」は、日本航空宇宙学会論文集69巻1号（2021年）に掲載された。JAXAの運用チームは、化学推進と大気抵抗を利用した高度低下、7段階の高度保持、271.5 kmでの1日、216.8 kmでの5日、181.1 kmでの3日の回帰軌道を報告した。 [今村ほか（2021）](https://www.jstage.jst.go.jp/article/jjsass/69/1/69_69_35/_article/-char/ja/) · [JAXAの運用詳細](https://www.satnavi.jaxa.jp/ja/wp-content/uploads/sites/3/2019/12/02_slatsMaterial-imamura.pdf)

## 公表高度との照合

前回取得したTLEの同一時刻の重複を除き、SGP4の平均長半径から地球の赤道半径を引いた。公表資料の運用日付で比較窓を決め、窓内のTLEを高度で選別せずに集計した。271.5 kmと216.8 kmでは、開始・切り替え付近を除く暦日を採用した。181.1 kmはJAXAが東京での撮像を報告した9月15日（日本時間）。167.4 kmはJAXA公表の保持終了時刻（9月30日9:42 JST）から7日遡った比較用の窓で、開始時刻は文献の保持日数から置いた。 [JAXAの運用詳細](https://www.satnavi.jaxa.jp/ja/wp-content/uploads/sites/3/2019/12/02_slatsMaterial-imamura.pdf) · [271.5 kmでの観測日程](https://www.jaxa.jp/projects/sat/slats/topics_j.html) · [181.1 kmでの撮像・最終保持の終了](https://www.jaxa.jp/press/2019/10/20191002a_j.html) · [JAXAの高度の定義](https://www.mext.go.jp/kaigisiryo/content/000034536.pdf)

| 公表高度 | TLE時点数 | TLEの中央値 | 公表値との差 | TLEの最小〜最大 |
| --- | ---: | ---: | ---: | ---: |
| 271.5 km | 67 | 271.442 km | −58 m | 271.224〜271.475 km |
| 216.8 km | 71 | 216.861 km | +61 m | 216.632〜216.993 km |
| 181.1 km | 1 | 181.196 km | +96 m | 181.196 km |
| 167.4 km | 30 | 167.353 km | −47 m | 165.718〜168.596 km |

![JAXAが報告した保持高度とTLEから再計算した平均軌道高度](literature-altitudes.png)

図の点線は論文が報告した250、240、230 km。これらの高度に対応する横ばい区間も見える。日付を独立に照合した4窓だけを表に載せた。中央値同士の近さから、高度推移と保持段階の照合にTLEを使える。181.1 kmの値は撮像日の1点分。167.4 kmでは中央値と公表値の差が47 mでも、比較窓に入るTLEの幅は約2.88 kmあった。

216.8 kmについてJAXAの終了審査資料は軌道保持精度を+121 m / −119 mと報告した。こちらのTLEは公称216.8 kmに対し−168〜+193 mだった。公表された運用では保持高度の設定自体を見直しており、同時刻の目標高度、GPS軌道決定値、JAXAの精度算出条件との突き合わせは保留した。 [JAXAの終了審査資料](https://www.mext.go.jp/kaigisiryo/content/000034536.pdf) · [216.8 kmでの目標見直し](https://www.satnavi.jaxa.jp/ja/wp-content/uploads/sites/3/2019/12/02_slatsMaterial-imamura.pdf)

## 5日回帰の経度をどこまで確かめられるか

JAXAが事前発表した5日おきの東京観測予定8回について、予定時刻の中央から次の降交点を計算した。前後で最も近いTLEを各1つ選び、それぞれSGP4で南向きの赤道通過を求め、UTCをUT1で代用したグリニッジ平均恒星時で概算の地球固定経度へ変換した。8回のうち先行TLEで求めた経度の幅は0.0235°。JAXAは大気抵抗の変動で降交点の経度誤差が−0.015°に達した後、目標高度の見直しを週1回から日次に変更し、8月22日以降は±0.0025°に収めたと報告している。 [JAXAの東京撮像予定](https://www.satnavi.jaxa.jp/ja/news/2019/06/28/245/index.html) · [JAXAの回帰軌道の結果](https://www.satnavi.jaxa.jp/ja/wp-content/uploads/sites/3/2019/12/02_slatsMaterial-imamura.pdf)

8月26日の同じ降交点でも、採用したTLEを前のものから後のものに替えると、経度は0.00368°変わった。公表された目標経度に対する誤差を追うには、この入力感度に加え、座標変換と当時の目標経度も揃える必要がある。この試算は5日回帰を大まかに追うところまでとした。

## 大気抵抗とのつながり

Kimotoほか（2022）は、搭載GPSによる軌道決定と機体姿勢・空力モデルから周回ごとの平均大気密度を推定した。2018年11月の比較では、経験モデルNRLMSISE-00の値が、この方法で求めた密度より約30〜40%高かったと報告した。今回のTLE比較で確認した量は軌道の高度と降交点経度。密度の数値を比較するには、同区間の姿勢、空力、推力の情報と同じ条件の大気モデルが必要になる。 [Kimotoほか（2022）、補足図S7](https://www.frontiersin.org/journals/space-technologies/articles/10.3389/frspt.2022.891753/full)

## 再計算

[取得手順](README.md#再実行)で保存したTLEファイルとSGP4を用いる。既存の開発環境にあるSciPyとMatplotlibを使用する。

```powershell
$data = 'runs/vleo-data-check'
$env:PYTHONPATH = (Resolve-Path "$data/deps").Path
python experiments/vleo_data_check/compare_literature.py --input "$data/slats-2018-2019.json" --output-dir "$data/literature"
```

[保存済みの集計](literature-results.json)に入力のSHA-256、比較窓、降交点ごとに使用したTLEの時刻を残した。再計算時には比較窓内の全TLEの高度差CSVと図も保存される。
