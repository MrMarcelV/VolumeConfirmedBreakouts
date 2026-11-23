import pandas as pd
import PolynomialMethods as pm
import numpy as np
import BreakoutModel as BM
from pathlib import Path

def StockReader(path):
    """Funciton that reads a csv file to return a pandas data frame with stock history"""
    return pd.read_csv(path,parse_dates=["date"]).sort_values("date").reset_index(drop=True)

def StockSlicer(StockData,index):
    """Function that takes price history and extracts 56 days from some starting index
    window=StockData.iloc[index:index+56]
    ClosingPrices=window["close"].to_numpy()
    Dates=window["date"]
    Volumes=window["volume"].to_numpy()
    OpeningPrices=window["open"].to_numpy()
    if len(ClosingPrices) < 56:
        return 0
    else:
        return ClosingPrices,Volumes,OpeningPrices"""
    pass

def GetHistory(DataPath:Path,TickerFile:str):
    FilePath=DataPath/TickerFile
    CompleteHistory = StockReader(FilePath)
    n=CompleteHistory.shape[0]
    return CompleteHistory,n

def DataAggregator(
        Model:BM.BreakoutTrainer,
        DataPath:Path,                  
        TickerList:Path,               
        ):
    """Function that aggregates data into feature array and label vector
    Args:
         Model: breakout model class
         DataPath: Path to where ticker history files are held, must be CSV files
         TickerList: Path to csv of which tickers will be used """
    
    ScreenedTickers = pd.read_csv(TickerList,usecols=["ticker"])
    for ticker in ScreenedTickers["ticker"]:
            CompleteHistory,n=GetHistory(DataPath,ticker+".csv")
            #loop through data and calcualte strategy values
            upper=[]
            lower=[]
            value=[]
            ClosingPrices=CompleteHistory["close"].to_numpy()
            OpeningPrices=CompleteHistory["open"].to_numpy()
            Volumes=CompleteHistory["volume"].to_numpy()
            breakout=[]
            Exit=[]
            features=[]
            nan4=[np.nan]*4
            #print(f"{ticker}")
            LastTick=ticker
            for index in range(0,n-55):
                CPs=ClosingPrices[index:index+56]
                Vols=Volumes[index:index+56]
                OPs = OpeningPrices[index:index+56]
                Stock=pm.Poly(window=56,Prices=CPs,Volumes=Vols)
                Stock.FourthFit()
                Up,Low,Val=Stock.Bands()
                upper.append(Up)
                lower.append(Low)
                value.append(Val)

                #make sure at least two days are processed
                if len(upper)>1 and (CPs[-1] > upper[-1]) and CPs[-2]<=upper[-2]:
                    Mag,Angle=Stock.MagnitudeAndAngle()
                    features.append([CPs[-1],Mag,Angle,Stock.Derivative()])
                    breakout.append(True)
                else:
                    features.append(nan4)
                    breakout.append(False)
                #make sure at least two days are processed and there is a preceeding breakout
                if len(lower)>1 and (CPs[-1] <= lower[-1]) and CPs[-2]>lower[-2] and any(breakout):
                    Exit.append(True)
                else:
                    Exit.append(False)
            Model.Breakouts.extend(breakout)
            Model.FeatureArray.extend(features)
            Model.LabelGenerator(breakout,Exit,OpeningPrices[55:])
    #Stock.HistoryVisualizer(CompleteHistory,ClosingPrices[55:],lower,upper,value,breakout,features,Exit,Ticker=f"{LastTick}")   


if __name__ == "__main__":
    root= Path(__file__).parent.parent
    ScreenedTickers = root/"data"/"ScreenedTickersTrain.csv"
    DataPath1 = root/"data"/"raw"/"2007_2009"
    DataPath2 = root/"data"/"raw"/"2012-2014" 
    Model=BM.BreakoutTrainer()
    DataAggregator(Model,DataPath1,ScreenedTickers)
    DataAggregator(Model,DataPath2,ScreenedTickers)   
            
    Model.ArrayBuilder()
    Model.CheckSize()
    Model.regression(learningRate=0.1,threshold=1e-8,epochs=3000)     
    Model.plot_history()
    #Stock.Visualizer(Dates,"MCHP")