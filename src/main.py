import pandas as pd
import PolynomialMethods as pm
import numpy as np
import trainer as Coach
from pathlib import Path

def StockReader(path):
    """Funciton that reads a csv file to return a pandas data frame with stock history"""
    return pd.read_csv(path,parse_dates=["date"]).sort_values("date").reset_index(drop=True)

def StockSlicer(StockData,index):
    """Function that takes price history and extracts 56 days from some starting index"""
    window=StockData.iloc[index:index+56]
    ClosingPrices=window["close"].to_numpy()
    Dates=window["date"]
    Volumes=window["volume"].to_numpy()
    OpeningPrices=window["open"].to_numpy()
    if len(ClosingPrices) < 56:
        return 0
    else:
        return ClosingPrices,Dates,Volumes,OpeningPrices

def GetHistory(root,TargetFolder,TickerFile):
    FilePath=root/"data"/"raw"/TargetFolder/TickerFile
    CompleteHistory = StockReader(FilePath)
    n=CompleteHistory.shape[0]
    return CompleteHistory,n
    
if __name__ == "__main__":
    root= Path(__file__).parent.parent
    Folder
    Files=sorted()

    FilePath=root/"data"/"raw"/"2012-2014"/"MCHP.CSV"

    CompleteHistory=StockReader(FilePath)
    #get total number of rows
    n=CompleteHistory.shape[0]


    #loop through data and calcualte strategy values
    upper=[]
    lower=[]
    value=[]
    ClosingPrices=[]
    OpeningPrices=[]
    breakout=[]
    Exit=[]
    features=[]
    nan4=[np.nan]*4
    Model=Coach.BreakoutTrainer() 
    for index in range(0,n-55):
        CPs,Date,Vols,OPs = StockSlicer(CompleteHistory,index)
        Stock=pm.Poly(window=56,Prices=CPs,Volumes=Vols)
        Stock.FourthFit()
        Up,Low,Val=Stock.Bands()
        upper.append(Up)
        lower.append(Low)
        value.append(Val)
        ClosingPrices.append(CPs[-1])
        OpeningPrices.append(OPs[-1])
        
        if (CPs[-1] > upper[-1]) and CPs[-2]<=upper[-2] and len(upper)>0:
            Mag,Angle=Stock.MagnitudeAndAngle()
            features.append([CPs[-1],Mag,Angle,Stock.Derivative()])
            breakout.append(True)
        else:
            features.append(nan4)
            breakout.append(False)

        if (CPs[-1] <= lower[-1]) and CPs[-2]>lower[-2] and len(lower)>0:
            Exit.append(True)
        else:
            Exit.append(False)
    Model.Breakouts.append(breakout)
    Model.FeatureArray.append(features)
    Model.LabelGenerator(breakout,Exit,OpeningPrices)
    Model.ArrayBuilder()
    Model.CheckSize()
           

    Stock.HistoryVisualizer(CompleteHistory,ClosingPrices,lower,upper,value,breakout,features,Exit)

    #Stock.Visualizer(Dates,"MCHP")