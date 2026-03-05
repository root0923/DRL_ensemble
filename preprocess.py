import tushare as ts
import pandas as pd
from get_tushare import TushareProcessor

INDICATORS = [
    "close_5_ema",
    "close_10_ema",
    "close_20_ema",
    "close_30_ema"
]
tic = 'SENSEX'

start_date = '2015-01-01'
stop_date = '2026-06-30'

dp = TushareProcessor('') # Tushare token

def get_data(ticker_list):
    ticker_list = [ticker_list]
    dp.download_data(ticker_list, start_date, stop_date, '1d')

    data = pd.read_csv(f'./dataset/full_data/{ticker_list[0]}.csv')
    data["date"] = pd.to_datetime(data["date"], format="%Y-%m-%d")
    data = dp.add_technical_indicator(data, INDICATORS)
    return data

def get_index_cn(tic):
    ts.set_token('')
    pro = ts.pro_api()
    df_temp = pro.index_daily(ts_code=tic, start_date=start_date, end_date=stop_date, adj='qfq')
    df_temp.columns = [
        "tic",
        "date",
        "close",
        "open",
        "high",
        "low",
        "pre_close",
        "change",
        "pct_chg",
        "volume",
        "amount",
    ]
    dataframe = df_temp[['tic', "date", "open", "high", "low", "close"]]
    dataframe["date"] = pd.to_datetime(dataframe["date"], format="%Y%m%d")
    dataframe["date"] = dataframe.date.apply(
        lambda x: x.strftime("%Y-%m-%d")
    )
    dataframe.sort_values(['date'], inplace=True)
    dataframe.dropna(inplace=True)
    data = dp.add_technical_indicator(dataframe, INDICATORS)
    dataframe.to_csv(f"./dataset/full_data/{tic}.csv", index=False)
    return data

def get_index_us(tic):
    ts.set_token('') # Tushare token
    pro = ts.pro_api()
    df_temp = pro.index_global(ts_code=tic, start_date=start_date, end_date=stop_date, adj='qfq')
    df_temp.columns = [
        "tic",
        "date",
        "open",
        "close",
        "high",
        "low",
        "pre_close",
        "change",
        "pct_chg",
        "swing",
        "volume"
    ]
    dataframe = df_temp[['tic', "date", "open", "high", "low", "close"]]
    dataframe["date"] = pd.to_datetime(dataframe["date"], format="%Y%m%d")
    dataframe["date"] = dataframe.date.apply(
        lambda x: x.strftime("%Y-%m-%d")
    )
    dataframe.sort_values(['date'], inplace=True)
    dataframe.dropna(inplace=True)
    data = dp.add_technical_indicator(dataframe, INDICATORS)
    dataframe.to_csv(f"./dataset/full_data/{tic}.csv", index=False)
    return data


def normalization(data):
    data['open0'] = data['open']
    data['close0'] = data['close']

    data['open'] = data['open'] / data['close'] - 1
    data['high'] = data['high'] / data['close'] - 1
    data['low'] = data['low'] / data['close'] - 1

    data['close_5_ema'] = data['close_5_ema'] / data['close'] - 1
    data['close_10_ema'] = data['close_10_ema'] / data['close'] - 1
    data['close_20_ema'] = data['close_20_ema'] / data['close'] - 1
    data['close_30_ema'] = data['close_30_ema'] / data['close'] - 1

    data['close'] = data['close'] / data['close'].shift(1) - 1

    data = data.iloc[30:, :]

    return data


if __name__ == "__main__":
    data = get_index_us(tic)
    data = normalization(data)
    # data = data[data['date'] >= '2023-01-01']
    data.to_csv(f"./dataset/full_pre_data/{tic}.csv", index=False)
