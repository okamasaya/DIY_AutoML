# 地球周回軌道の投入・補正を公開記録から照合する

過去の民生ミッション3件で、計画と飛行後に得られた値を比較した。ISSは低軌道上のリブースト、Sentinel-1Aは太陽同期軌道への投入、ARTEMISは静止トランスファー軌道（GTO）への投入から通信衛星の運用位置に達するまでを扱う。差の符号は観測由来の値から計画値を引いた向きとした。

| 事例 | 比較した量 | 結果 | 推進剤 |
| --- | --- | --- | --- |
| ISS / Progress 91P、2025年7月16日 | リブーストの速度変化 \(Δv\) | 計画1.09 m/s、加速度計7台から再計算した中央値1.097 m/s。範囲1.095〜1.107 m/s | ISSの代表質量と比推力300秒を置くと計画側155.5 kg、計測側156.5 kg相当 |
| Sentinel-1A、2014年4月3日 | 投入時の軌道長半径、傾斜角 | 長半径 −7.8264 km、傾斜角 −0.01625° | 基準地上軌跡を取得するまでの運用報告は8.4 kg |
| ESA ARTEMIS、2001年7月12日〜2003年1月31日 | 投入時のGTO、復旧後の運用位置 | GTO遠地点 −18,366 km、近地点 −268 km。復旧後は予定経度の東経21.5°に到達し、傾斜角1.6°が残った | 初期復旧の化学推進剤は1,449 kg。運用位置到達までの公表残量からの差引は1,479 kg |

## ISSの低軌道リブースト

NASA GlennのFig. 3〜9から、SAMSのX軸平均加速度と加速時間を転記した。報告と同じ \(g = 9.81\) m/s²を使い、センサーごとに \(Δv = g \times 10^{-6} \times a_{μg} \times t\) を求めた。中央値は計画を約0.007 m/s上回った。7台は同じISSで同じ事象を計測しており、最小・最大はセンサー間のばらつきを表す。 [NASA Glennのリブースト計測報告](https://gipoc.grc.nasa.gov/pims/pimsdocs/public/ISS%20Handbook/hb_vib_vehicle_Progress_91P_Reboost_2025-07-16.pdf)

図の表示刻み0.1 µgと1秒に独立な一様丸め誤差を仮定し、UC_AutoMaiLの `add_quantization_covariance` と `propagate_covariance` で各センサーの \(Δv\) に伝播した。丸めだけの標準偏差は各台で約0.00049〜0.00050 m/s。元の計測精度や振動、5秒平均処理による時刻判定、センサー間の共通誤差、計画自体の精度はこの値の範囲外にある。 [NASA Glennの計測・処理条件](https://gipoc.grc.nasa.gov/pims/pimsdocs/public/ISS%20Handbook/hb_vib_vehicle_Progress_91P_Reboost_2025-07-16.pdf)

軌道半径6,771 km（平均地球半径＋仮定高度400 km）の円軌道に、中央値の \(Δv\) が接線方向に瞬時に加わる二体モデルを置くと、軌道長半径は約1.94 km増える。NASAの高度上昇の計画値は約1.93 km。SAMSは加速度を計測するため、前後の高度の観測差は保留した。地球の \(GM\) はJPL DE440値を使った。 [NASAの計画値と計測対象](https://gipoc.grc.nasa.gov/pims/pimsdocs/public/ISS%20Handbook/hb_vib_vehicle_Progress_91P_Reboost_2025-07-16.pdf) · [地球の平均半径](https://nssdc.gsfc.nasa.gov/planetary/factsheet/earthfact.html) · [JPLの定数](https://ssd.jpl.nasa.gov/astro_par.html)

推進剤はNASAのISS代表質量419,725 kgを使い、理想ロケット方程式で換算した。比推力を250、275、300、320秒と置いた場合、観測由来の \(Δv\) に対応する量はそれぞれ187.8、170.7、156.5、146.7 kg。比推力の4値は感度を見るための仮定であり、当日の機体質量と実効比推力、実使用量は特定できていない。 [NASAのISS諸元](https://www.nasa.gov/international-space-station/space-station-facts-and-figures/) · [NASAのロケット方程式](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/ideal-rocket-equation/)

## Sentinel-1Aの太陽同期軌道投入

ESA運用チームのTable 1にある同じ座標系の接触軌道要素（osculating J2000）を使った。運用チームは投入直後に複数の軌道解を得ており、その後Troll局の距離・角度追跡を加えた推定が、さらに後の追跡でも確認された。 [ESAの投入追跡報告、Table 1](https://issfd.org/2015/files/downloads/papers/137_Martin-Serrano.pdf)

| 軌道要素 | 計画 | 追跡解 | 差 | 差 ÷ 要求分散の1σ幅 |
| --- | ---: | ---: | ---: | ---: |
| 長半径 (km) | 7,064.5360 | 7,056.7096 | −7.8264 | −2.61 |
| 離心率 | 0.000798999 | 0.000743475 | −0.000055524 | −0.28 |
| 傾斜角 (°) | 98.265243 | 98.248994 | −0.016249 | −0.54 |
| 昇交点赤経 (°) | 101.939637 | 101.957822 | +0.018185 | +0.36 |

傾斜角の差は原表では −0.016250°で、表示値の引き算とは0.000001°異なる。1σ幅は原表の打ち上げ分散要求で、計画からのずれの大きさを読む基準に使った。長半径から二体近似で計算した周期は5,909.31秒から5,899.49秒へ短くなった。−9.82秒/周は、地上追跡で通過時刻の早まりが約9秒/周ずつ増えたという報告と方向・規模が整合する。通過時刻には地上局と地球自転の幾何も影響する。 [ESAの投入追跡報告、Table 1と通過時刻の記録](https://issfd.org/2015/files/downloads/papers/137_Martin-Serrano.pdf)

全緯度で基準地上軌跡を取得した同年8月4日までに、ESAの報告では約500回のマヌーバで推進剤8.4 kgを消費した。地上軌跡取得の運用全体の値なので、投入時の長半径差に帰属する消費の内訳は未確定。 [ESAの軌道取得キャンペーン報告、Fig. 11と結論](https://issfd.org/2015/files/downloads/papers/134_Vasconcelos.pdf)

## ARTEMISの静止軌道復旧

ESAの投入記録では、GTOの計画遠地点35,853 kmに対して投入後は17,487 km、近地点は858 kmに対して590 kmだった。傾斜角は計画2°、投入後2.94°。Aleniaの運用報告論文では計画・投入後の遠地点が35,837 km・17,518 kmで、差は −18,319 km。2資料間で遠地点不足量は47 km異なる。投入時点の定義や処理履歴は揃えられていないため、同じ資料内で差を計算した。 [ESAの投入・初期復旧報告](https://www.esa.int/ga/articles/artemis-recovery-operation-continuing-successfully) · [Mazzini・Tamiliaの運用報告論文](https://www.researchgate.net/publication/253441246_The_Artemis_Satellite_Unexpected_Trip_to_GEO_Orbit)

初期復旧で約31,000 kmの待機軌道に達した時点までに、化学推進剤1,519 kgのうち1,449 kgを使用した。約18か月後、衛星は予定の東経21.5°に到達し、傾斜角1.6°が残った。到達時点で公表された残量は化学推進剤40 ± 10 kg、キセノン25 kg。初期搭載量から化学推進剤の残量を差し引くと、使用量の中心値は1,479 kg、残量の幅だけを反映した範囲は1,469〜1,489 kgになる。 [ESA BR-250刊行情報](https://www.esa.int/publications/about-us/publications/esa-br-250-more-than-thirty-years-of-pioneering-space-activities) · [同書のARTEMIS節（公開ミラー）](https://doczz.net/doc/3409346/esa-achievements) · [ESAの復旧完了報告](https://www.esa.int/articles/esa-s-artemis-satellite-reaches-geostationary-orbit-from-total-loss-to-full-recovery)

Aleniaの論文にある通常の投入シーケンスの消費見積もりは約1,184 kg。残量差引の中心値と比べると、復旧後の運用位置に達するまでに化学推進剤を約295 kg多く使った計算になる。別資料の公称計画と残量を突き合わせた概算で、電気推進に使ったキセノンの総量は未確定。 [Aleniaの通常投入の見積もり](https://www.researchgate.net/publication/253441246_The_Artemis_Satellite_Unexpected_Trip_to_GEO_Orbit) · [ESA BR-250の残量記録（公開ミラー）](https://doczz.net/doc/3409346/esa-achievements)

## 再計算

リポジトリ直下で、UC_AutoMaiLの依存関係を導入したPythonから実行する。入力は [公表値と仮定のJSON](inputs.json) に収録した。再計算にネット接続は不要。

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python experiments/orbital_mission_review/run.py --output runs/orbital-mission-review/results.json
```

[保存済み結果](results.json) には入力のSHA-256、センサー7台の計算行、各事例の計画との差、推進剤の換算条件を入れた。取得できたのは公表済みのセンサー集計や軌道要素までで、各投入に対する3次元の誤差時系列、RMSE、EKFの被覆は未評価。NASAのISS公開OEMはマヌーバ後や惰性飛行中の予報状態を収録する。ISS加速度計の元データと、同時刻の飛行後再構成軌道を確保できたときに再開する。 [NASA PIMS加速度データの取得案内](https://gipoc.grc.nasa.gov/wp/pims/acceleration-archives/) · [NASAのISS軌道データ仕様](https://www.nasa.gov/general/spaceflight-nasa-gov-has-been-retired/) · [参照や結論を保留した記録](../../docs/EXPERIMENT_FAILURES.md#地球周回軌道を照合したときの保留事項)
