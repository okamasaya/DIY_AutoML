---
title: "DIY AutoMLをUC_AutoMaiL 0.4.1a2としてPyPIに公開しました"
emoji: "📦"
type: "tech"
topics: ["python", "automl", "機械学習", "時系列解析", "pypi"]
published: false
---

モデルの評価値を出したあと、どのデータを使い、どこで候補を選び、何を最後に評価したのかを見返したくなることがあります。その記録を手元に残せるように、DIY AutoMLを開発してきました。2026年12月1日、Pythonパッケージ **UC_AutoMaiL `0.4.1a2`** を本番PyPIに公開しました。 [DIY AutoMLを作り始めた理由](https://zenn.dev/okamasaya/articles/diy-automl-evaluation-framework) · [PyPIの公開ページ](https://pypi.org/project/uc-automail/0.4.1a2/)

## 公開版を入れてみる

Python 3.12以降の仮想環境で実行します。α版のため、この記事では版を指定しています。

```sh
python -m pip install "uc-automail==0.4.1a2"
python -m uc_automail --version
```

`UC_AutoMaiL 0.4.1a2` と表示されたら導入できています。Pythonからは `import uc_automail as uc_al` で読み込めます。 [Python APIとCLIの使用例](https://github.com/okamasaya/DIY_AutoML/blob/426710f5cf8633c34feb43c15a7c91cad75b0699/PyPI/README.pypi.md)

公開版を新しいWindowsの仮想環境に入れてIrisを試すと、学習側の5分割でSVMが選ばれ、保留した30件のうち29件が正解でした。図付きExcelを開くと、候補を比べた成績と、選定したモデルを最後に評価した成績をそれぞれ確認できます。 [Irisの試用手順](https://github.com/okamasaya/DIY_AutoML/blob/426710f5cf8633c34feb43c15a7c91cad75b0699/PyPI/TRIAL.md)

## 予測の点数に加えて、区間も見直せるようにした

今回の時系列機能では、同じ時点を起点に1・3・5ステップ先などを評価できます。また、結果が確定した過去の予測から、次に出す予測区間を更新できます。Excelには、何点で評価し、そのうち何点が区間に入り、区間の幅がどれくらいだったかを残します。 [複数ステップ先の予測と評価条件](https://github.com/okamasaya/DIY_AutoML/blob/426710f5cf8633c34feb43c15a7c91cad75b0699/docs/SERIES_FORECAST.md)

区間を更新するとどんな変化が出るか、点予測と採用モデルを揃えて比べました。区間の幅と、そこから外れた値までの距離をまとめた95%区間スコアは、小さい方が良い指標です。AirPassengersでは更新後に74.5%下がり、家電消費電力量では30.9%上がりました。同じ更新方法でも、使う系列によって結果が変わります。 [8ケースの比較条件と結果](https://github.com/okamasaya/DIY_AutoML/blob/426710f5cf8633c34feb43c15a7c91cad75b0699/experiments/horizon_wheel_regression/README.md#記事用の比較)

まず試すならIrisで、Excelの学習側と保留側の数字を見比べてみてください。時系列を使う場合は、実測値が何点区間に入ったかと、区間幅を一緒に見るところから始められます。 [公開版の変更点と再現手順](https://github.com/okamasaya/DIY_AutoML/blob/426710f5cf8633c34feb43c15a7c91cad75b0699/PyPI/candidates/0.4.1a2/RELEASE_NOTES.md)


## 追記
ビジネス向けのアプリが出来ました。
QtベースにWindows版とMac版にしております。

[データを入れると、何が手元に残る？ Excelと3つの実験で読む機械学習の不確かさ](https://zenn.dev/okamasaya/articles/diy-automl-business-three-experiments)

[ダウンロード](https://github.com/okamasaya/DIY_AutoML/releases)


使用感などのコメントなどをよろしくお願いします。
