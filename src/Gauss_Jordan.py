import numpy as np

def Elimination (MatrixA,VectorB):
    """Function that solves a linear system of equations via gauss jordan for square matrix inputs"""
    #check data type
    if not (isinstance(MatrixA,np.ndarray) and isinstance(VectorB,np.ndarray)):
        raise TypeError("Matrix and vector must be NumPy arrays")
    
    #get size of matrix
    n,m=MatrixA.shape
    ColumnIndex=0
    RowIndex=0

    #make augmented matrix
    Aug=np.column_stack((MatrixA,VectorB)).astype(float)

    #Guassian Elimination Loop
    while m>ColumnIndex:
        """check for largest value in first column"""
        #get absolute value of first column
        ColSlice=np.abs(Aug[RowIndex:,ColumnIndex])
        #get position of largest value
        MaxVal=np.max(ColSlice)
        if MaxVal <= 1e-10:
            return "Matrix is singular"
        
        #SwapRows
        TargetRow=np.argmax(ColSlice)+RowIndex
        Aug[[RowIndex,TargetRow]]=Aug[[TargetRow,RowIndex]]

        #Divide Row by position to make pivot
        Aug[RowIndex]=Aug[RowIndex]*1/Aug[RowIndex,ColumnIndex]

        #check row and begin zeroing out from top to bottom
        for i in range (0,n):
            if i == RowIndex:
                continue
            ValToZero=Aug[i,ColumnIndex]
            Aug[i]+=Aug[RowIndex]*(-ValToZero)
        
        RowIndex += 1
        ColumnIndex += 1
    
    return Aug[:m,-1]



