#Script that grabs ticker data for specified date ranges
import schwabdev
import os
from dotenv import load_dotenv
import logging
import pandas as pd
from datetime import datetime
from pathlib import Path
import time
import csv

logging.basicConfig(level=logging.INFO)
#Downloading new ticker data requires a Schwab developer account (developer.schwab.com) with an approved app.
#Point this at your own .env containing app_key, app_secret and callback for that app.
#Not needed to reproduce the results, the downloaded data is already in data/raw.
load_dotenv(r"C:\Users\mrmar\Secrets\.env")

#get excel path and open workbook
root=Path(__file__).parent.parent # two levels above
NasdaqTickers=pd.read_excel(root/"data"/"nasdaq_screener_261101.xlsx")
#get ticker list and convert to 
tickerList=NasdaqTickers["Symbol"].dropna().astype(str).str.strip().to_list()

#open connection with schwab
client =schwabdev.Client(os.getenv("app_key"),os.getenv("app_secret"),os.getenv("callback"))
#make csv file for tickers with no data
failpath= root/"data"/"raw"/"2024-2026"/"failed.csv"
with open(failpath,"a",newline="") as f:
    writer =csv.writer(f)
    #iterate over ticker list, start from where it failed prior
    for indx,t in enumerate(tickerList):
        response=client.price_history(symbol=t,
                                    periodType="year",
                                    frequencyType="daily",
                                    startDate=datetime(2024,11,16),
                                    endDate=datetime(2026,11,16))
        if response.ok:
            data = response.json()
            candles=data["candles"]

            #check if no data write to csv go to next iteration
            if not candles:
                writer.writerow([indx,t,"No Candles"])
                continue

            #convert candles to pandas dataframe
            df=pd.DataFrame(candles)
            #convert datetime to readable human format
            df["date"]=pd.to_datetime(df["datetime"],unit="ms").dt.date
            #export data to csv per ticker
            df.to_csv(root/"data"/"raw"/"2024-2026"/f"{t}.csv",index=False)
            #print index incase script fails to not have to start over
            print(f"{indx}, {t}")

        else:
            print(f"Error {response.status_code}:{response.text}")
        #pause loop to not exceed schwab request limit
        time.sleep(1)
