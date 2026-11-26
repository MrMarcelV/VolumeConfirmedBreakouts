import pandas as pd
import numpy as np

class BackTester:
    def __init__(self,Predictions,Opens,Closes,Breakouts,Exits,Tickers,Dates):
        self.Predictions=Predictions
        self.Opens=Opens
        self.Closes=Closes
        self.Breakouts=Breakouts
        self.Exits=Exits
        self.Tickers=Tickers
        self.Dates=Dates
        

    def ModelRun(self,Threshold):
        """Method that recieves array data and simulates trades
        only finished trades are recorded, positions still open when a ticker's data ends are counted in self.Unfinished"""
        Trades=[]
        Unfinished=0
        PositionOpen = False
        LastTicker=""
        n=len(self.Breakouts)
        for i in range(0,n):
            if LastTicker != self.Tickers[i]:
                if PositionOpen: #previous ticker ended with a position open, trade never finished
                    Unfinished+=1
                PositionOpen=False
                LastTicker = self.Tickers[i]

            if i+1>=n or self.Tickers[i+1]!=self.Tickers[i]: #check if ticker has changed or if on last day of ticker
                continue
            
            #entry and exit both trade at next day's open
            if self.Breakouts[i] and self.Predictions[i] >= Threshold and (not PositionOpen):
                EntryPrice=self.Opens[i+1]
                PositionOpen =True
                EntryDate=self.Dates[i+1]
            elif self.Exits[i] and PositionOpen:
                Trades.append({"Ticker":self.Tickers[i],
                                    "Entry Date": EntryDate,
                                    "Exit Date":self.Dates[i+1],
                                    "Entry Price":EntryPrice,
                                    "Exit Price":self.Opens[i+1],
                                    "Return": self.Opens[i+1]-EntryPrice,
                                    "Days Held":self.Dates[i+1]-EntryDate})
                PositionOpen=False #trade closed, free to enter on a later breakout

        if PositionOpen: #last ticker in the data ended with a position open
            Unfinished+=1
        self.Trades,self.Unfinished=Trades,Unfinished #keep the latest run's results on the object
        print(f"Threshold {Threshold}: finished trades {len(Trades)}, unfinished (excluded) {Unfinished}")
        return Trades
                    




