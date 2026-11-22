import pandas as pd
import PolynomialMethods as pm
import numpy as np

class BreakoutTrainer:
    def __init__(self):
        self.Breakouts = [] 
        self.LabelVector = [] #python list of labels for training
        self.FeatureArray = []
        
    def LabelGenerator(self,Breakouts,ExitPoints,OpeningPrices,cost=0.003):
        """Function that generates vector array for judging breakout events for one stock and appends it to the compelete label vector"""
        n=len(Breakouts)
        LabelVector=[np.nan]*n
        #Loop through breakout
        for i in range(0,n):
            if not Breakouts[i]: #if breakout event happened search for next closest exit pt
                continue
            else:
                try: #if no exit point in data exclude from training labels
                    ExitIndex=ExitPoints.index(True,i)
                except ValueError:
                    continue
                if ExitIndex + 1 >=n : #if exit point is last day no sell data for next day exclude
                    continue

                PurchasePrice = OpeningPrices[i+1] #get entry price (next days open after breakout)
                SellPrice=OpeningPrices[ExitIndex+1] #get exit price (next days open after closing event)
                LabelVector[i]=SellPrice > PurchasePrice #+PurchasePrice*(1+cost) factor in some cost for broker fees etc

        self.LabelVector.extend(LabelVector)

    def ArrayBuilder(self):
        """Takes python lists of appended breakouts and labels and changes their dims to be used by the regression system"""
        Breakouts= np.asarray(self.Breakouts,dtype=bool)
        Y=np.asarray(self.LabelVector,dtype=float)
        A=np.asarray(self.FeatureArray,dtype=float)
        mask = Breakouts & ~np.isnan(Y) #make list where if true it means valid breakout and Label present, use to trim down full feautre and label vector
        Y = Y[mask]
        A=A[mask][:,1:]

        self.X, self.Y=A,Y
        #print(Y)
        #print(A)

    def CheckSize(self):
        print (f"Feature Array Dims {self.X.shape},Label Vector Dims {self.Y.shape}")

    def LogLoss(self,Probs:np.ndarray,labels:np.array):
        """Log loss function for determining error between predicted values and label values
            Args:
                Probs: Probability values outputed by model
                labels: label values from training data"""
        return(-(labels*np.log(Probs)+(1-labels)*np.log(1-Probs)))

    def Gradient(self,Probs,Labels) -> tuple[np.ndarray,np.ndarray]:
        """Function that determines gradient of log loss, defined as
            dL/dp*dp/dz*dz/dw and dL/dp*dp/dz*dz/db where: 
                dl/dp is derivative of log loss with respect to probability
                dp/dz is derivative of probability with respect to pre-activated values
                dz/dw is derivative of pre-activated values with respect to weights
                dz/db is derivatve of pre-activated values with respect to bias
                
                dl/dp=-y/p + (1-y)/(1-p)
                dp/dz=p(1-p)
                dz/dw=X
                dL/dw=X.T@[p-y]
                dl/dw=[p-y]"""
        return(self.X.T@(Probs-Labels),Probs-Labels)


    def regression(self,learningRate,threshold,epochs):
        n,m=self.X.shape
        Weights=np.zeros(m)
        Bias=0.0
        PreviousLoss=0.0
        for i in range (0,epochs):
            while True:
                pre_Activation=self.X@Weights+Bias #calculate model values
                Probabilities = 1 / (1 + np.exp(-pre_Activation)) #convert to probability
                Loss=self.LogLoss(Probs=Probabilities,labels=self.Y) #calculate loss vector
                Mean_L=Loss.sum()/n #caclulate average loss
                if abs(Mean_L-PreviousLoss) < threshold:
                    break
                PreviousLoss=Mean_L
                gradient_w,gradient_b=self.Gradient(Probs=Probabilities,Labels=self.Y) #calculate gradient matrix
                Weights=Weights-learningRate*gradient_w/n #update weights
                Bias=Bias-learningRate*gradient_b.mean() #update bias




        


