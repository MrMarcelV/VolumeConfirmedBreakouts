#script that takes in stock data and screens for a random 100 for training based on dollar volume evaluated for the first 52 days of data
import os
import pandas as pd
from datetime import datetime
from pathlib import Path
import csv

#Main screen is dollar volume floor of 10million and at least 52 trading days
Floor = 10e6
MinDays = 52

#get list of all files in folder
root= Path(__file__).parent.parent

def screener(folder):
    """function that takes a folder and goes through CSV tickers to see if they pass the dollar volume check
    returns a list of valid tickers"""
    passed_tickers=[]
    
    #iterate through files in folder
    for file_path in sorted(folder.glob("*.csv")):
        #put file contents into dataframe
        df=pd.read_csv(file_path,parse_dates=["date"])
        screenData = df.head(MinDays)

        #check if number of entries less than MinDays if so skip
        if len(screenData)<MinDays:
            continue

        #determine median value of dollarVolume and append if greater than minimum
        med_dv=(screenData["close"]*screenData["volume"]).median()
        if med_dv>=Floor:
            passed_tickers.append({"ticker": file_path.stem,"med_dv":med_dv})

    return pd.DataFrame(passed_tickers,columns=["ticker","med_dv"])

#process data sets and merge to keep shared tickers
set1=screener(root/"data"/"raw"/"2020-2022")
set2=screener(root/"data"/"raw"/"2024-2026")
combinedSet=set1.merge(set2[["ticker"]],on='ticker')

#get random sample with fixed seed
trainingSample=combinedSet.sample(n=100,random_state=38)

trainingSample.to_csv(root/"data"/"ScreenedTickersTest.csv",index=False)
