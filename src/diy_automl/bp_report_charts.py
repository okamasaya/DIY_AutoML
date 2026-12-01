"""Native Excel charts for the BP desktop evaluation report."""

from openpyxl.chart import BarChart, Reference
from openpyxl.chart.data_source import AxDataSource, NumData, NumVal, StrData, StrRef, StrVal


def horizontal_bars(sheet, first_row, last_row, value_columns, number_format):
    chart = BarChart(type="bar", gapWidth=70)
    chart.width, chart.height = 22, 8.5
    chart.x_axis.scaling.orientation = "maxMin"  # Highest-ranked method at the top.
    chart.x_axis.tickLblPos = "low"
    chart.y_axis.crosses = "max"
    chart.y_axis.numFmt = number_format

    categories = Reference(sheet, min_col=1, min_row=first_row, max_row=last_row)
    labels = [str(sheet.cell(row, 1).value or "") for row in range(first_row, last_row + 1)]
    label_cache = StrData(ptCount=len(labels), pt=[StrVal(idx=i, v=label) for i, label in enumerate(labels)])
    for column in value_columns:
        values = Reference(sheet, min_col=column, min_row=first_row - 1, max_row=last_row)
        chart.add_data(values, titles_from_data=True)
        series = chart.series[-1]
        heading = str(sheet.cell(first_row - 1, column).value)
        series.tx.strRef.strCache = StrData(ptCount=1, pt=[StrVal(idx=0, v=heading)])
        series.cat = AxDataSource(strRef=StrRef(f=str(categories), strCache=label_cache))
        numbers = [float(sheet.cell(row, column).value) for row in range(first_row, last_row + 1)]
        series.val.numRef.numCache = NumData(
            formatCode=number_format, ptCount=len(numbers), pt=[NumVal(idx=i, v=value) for i, value in enumerate(numbers)],
        )
    return chart


def method_chart(sheet, scores, metric, *, bounded=False):
    chart = horizontal_bars(sheet, 2, 1 + len(scores), (4,), "0.00")
    chart.x_axis.title, chart.y_axis.title = "メソッド", metric
    chart.legend = None
    chart.series[0].graphicalProperties.solidFill = "234D85"
    if bounded:
        chart.y_axis.scaling.min = -1 if min(scores) < 0 else 0
        chart.y_axis.scaling.max = 1
    else:
        chart.y_axis.scaling.min = min(0, min(scores))
        if max(scores) <= 0 and min(scores) < 0:
            chart.y_axis.scaling.max = 0
    return chart


def holdout_chart(class_sheet, summary_sheet):
    if class_sheet.max_row > 21:
        heading = "保留データの正解と誤分類（件）"
        chart = horizontal_bars(summary_sheet, 4, 5, (2,), "0")
        chart.legend = None
        chart.series[0].graphicalProperties.solidFill = "0A6D60"
        chart.x_axis.title = "分類結果"
    else:
        heading = "ラベル別の保留評価（正解と見逃しの件数）"
        chart = horizontal_bars(class_sheet, 2, class_sheet.max_row, (3, 4), "0")
        chart.grouping = "stacked"
        chart.overlap = 100
        chart.legend.position = "t"
        chart.series[0].graphicalProperties.solidFill = "0A6D60"
        chart.series[1].graphicalProperties.solidFill = "AE602C"
        chart.height = max(chart.height, 2.5 + (class_sheet.max_row - 1) * .64)
        chart.x_axis.title = "ラベル"
    chart.y_axis.title = "件数"
    chart.y_axis.scaling.min = 0
    return heading, chart
