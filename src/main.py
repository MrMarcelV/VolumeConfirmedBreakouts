import pandas as pd
import PolynomialMethods as pm
import numpy as np
from pathlib import Path

def StockReader(path):
    """Funciton that reads a csv file to return a pandas data frame with stock history"""
    return pd.read_csv(path,parse_dates=["date"]).sort_values("date").reset_index(drop=True)

def StockSlicer(StockData,index):
    """Function that takes price history and extracts 56 days from some starting index"""
    window=StockData.iloc[index:index+56]
    Prices=window["close"].to_numpy()
    Dates=window["date"]
    Volumes=window["volume"].to_numpy()
    if len(Prices) < 56:
        return 0
    else:
        return Prices,Dates,Volumes
    
    
if __name__ == "__main__":
    root= Path(__file__).parent.parent
    FilePath=root/"data"/"raw"/"2007_2009"/"MCHP.CSV"

    CompleteHistory=StockReader(FilePath)
    #get total number of rows
    n=CompleteHistory.shape[0]

    #loop through data and calcualte strategy values
    upper=[]
    lower=[]
    value=[]
    closes=[]
    breakout=[]
    features=[]
    nan4=[np.nan]*4
    for index in range(0,n-55):
        CPs,Date,Vols = StockSlicer(CompleteHistory,index)
        Stock=pm.Poly(window=56,Prices=CPs,Volumes=Vols)
        Stock.FourthFit()
        Up,Low,Val=Stock.Bands()
        upper.append(Up)
        lower.append(Low)
        value.append(Val)
        closes.append(CPs[-1])
        
        if (CPs[-1] > upper[-1]) and CPs[-2]<=upper[-2] and len(upper)>0:
            Mag,Angle=Stock.MagnitudeAndAngle()
            features.append([CPs[-1],Mag,Angle,Stock.Derivative()])
            breakout.append(True)
        else:
            features.append(nan4)
            breakout.append(False)
            

    Stock.HistoryVisualizer(CompleteHistory,closes,lower,upper,value,breakout,features)

    #Stock.Visualizer(Dates,"MCHP")