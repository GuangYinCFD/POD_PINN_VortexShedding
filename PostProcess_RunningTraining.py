# -*- coding: utf-8 -*-
"""
Created on Wed Dec  4 18:52:24 2024

@author: 12237
"""

# -*- coding: utf-8 -*-
"""
Created on Wed Nov 13 23:05:18 2024

@author: 12237
"""




import sys
 
from scipy.io import loadmat
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import fsolve, root
import random
import itertools
from torch.utils.data import DataLoader, TensorDataset
from itertools import cycle
  

# Eqs parameters
  
# reproducible
torch.manual_seed(1234)  
np.random.seed(1234)

DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 
print(DEVICE)
# CUDA support 
 
from scipy.interpolate import Rbf

class CustomedNet_update_trainingwithClosure():
    def __init__(self, equationMatrixFile=None, TimeseriesFile=None, Ntraining_Sample=None, NResi_Sample=None, ResidueTimeseriesFile=None, weight=None):
        
        eqsdata = np.load(equationMatrixFile)
        
        self.Mu = eqsdata['Mu']
        self.Mp = eqsdata['Mp']
        
        dataT = loadmat(TimeseriesFile)
        dataR = loadmat(ResidueTimeseriesFile)

        Time_span0 = dataT['Time_span']
        Time_span = Time_span0[:,0:300]
        
        timelength = len(Time_span[0,:])
        self.SampleIndex            =   random.choice(range(timelength), Ntraining_Sample)
         
        self.Time_Labeled                 =   Time_span[0,self.SampleIndex].T[:,None]
        ProjectTimeseries_U_labeled       =   dataT['ProjectTimeseries_U'][0:self.Mu,self.SampleIndex]
        ProjectTimeseries_P_labeled       =   dataT['ProjectTimeseries_P'][0:self.Mp,self.SampleIndex]
        ProjectTimeseries_Residue_labeled =   dataR['ProjectTimeseries_Residue'][0:self.Mu,self.SampleIndex]
        
        m,Nt= dataT['ProjectTimeseries_U'].shape
        
        self.lb   = torch.tensor(Time_span[0,0]).float().to(DEVICE) 
        self.ub   = torch.tensor(Time_span[0,-1]).float().to(DEVICE) 
        
        
        self.proj_std     =  torch.tensor( np.hstack(( np.hstack((dataT['proj_std'][0:self.Mu,0],dataT['proj_std'][m:m+self.Mp,0])), dataR['projR_std'][0:self.Mu,0] ))   ).float().to(DEVICE)
        self.proj_mean    =  torch.tensor( np.hstack(( np.hstack((dataT['proj_mean'][0:self.Mu,0],dataT['proj_mean'][m:m+self.Mp,0])), dataR['projR_mean'][0:self.Mu,0] )) ).float().to(DEVICE) 
 
        self.labeled_inputs  = torch.tensor( self.Time_Labeled ).float().to(DEVICE)
        self.labeled_outputs = torch.tensor( np.hstack((np.hstack((ProjectTimeseries_U_labeled.T,ProjectTimeseries_P_labeled.T)),ProjectTimeseries_Residue_labeled.T))             ).float().to(DEVICE)
    
        
        self.Aeqs              =  torch.tensor(  eqsdata['Aeqs']  ).float().to(DEVICE)
        self.A_BC_eqs          =  torch.tensor(  eqsdata['A_BC_eqs']  ).float().to(DEVICE)
        self.Ap_BC_eqs         =  torch.tensor(  eqsdata['Ap_BC_eqs']  ).float().to(DEVICE)
        self.Apeqs             =  torch.tensor(  eqsdata['Apeqs']  ).float().to(DEVICE)
        self.Apeqs_div         =  torch.tensor(  eqsdata['Apeqs_div']  ).float().to(DEVICE)
        self.Ap_BC_eqs_div     =  torch.tensor(  eqsdata['Ap_BC_eqs_div']  ).float().to(DEVICE)
        
        self.Bp_BC_eqs         =  torch.tensor(  eqsdata['Bp_BC_eqs']  ).float().to(DEVICE)
        self.Bp_eqs            =  torch.tensor(  eqsdata['Bp_eqs']  ).float().to(DEVICE)
        self.Bp_eqs_div        =  torch.tensor(  eqsdata['Bp_eqs_div']  ).float().to(DEVICE)
        self.Bp_BC_eqs_div     =  torch.tensor(  eqsdata['Bp_BC_eqs_div']  ).float().to(DEVICE)
        
         
        
        self.Bpforu_BC_eqs     =  torch.tensor(  eqsdata['Bpforu_BC_eqs']  ).float().to(DEVICE)
        self.Bpforu_eqs        =  torch.tensor(  eqsdata['Bpforu_eqs']  ).float().to(DEVICE)
        self.Bu_U0_BC_eqs      =  torch.tensor(  eqsdata['Bu_U0_BC_eqs']  ).float().to(DEVICE)
        self.Bu_U0_eqs         =  torch.tensor(  eqsdata['Bu_U0_eqs']  ).float().to(DEVICE)
        self.Bu_nu_BC_eqs      =  torch.tensor(  eqsdata['Bu_nu_BC_eqs']  ).float().to(DEVICE)
        self.Bu_nu_eqs         =  torch.tensor(  eqsdata['Bu_nu_eqs']  ).float().to(DEVICE)
        
        
        
        self.Cp1_BC_eqs        =  torch.tensor(  eqsdata['Cp1_BC_eqs']  ).float().to(DEVICE)
        self.Cp1_eqs           =  torch.tensor(  eqsdata['Cp1_eqs']  ).float().to(DEVICE)
        self.Cp1_BC_eqs_div    =  torch.tensor(  eqsdata['Cp1_BC_eqs_div']  ).float().to(DEVICE)
        self.Cp1_eqs_div       =  torch.tensor(  eqsdata['Cp1_eqs_div']  ).float().to(DEVICE)
        self.Cp2_BC_eqs        =  torch.tensor(  eqsdata['Cp2_BC_eqs']  ).float().to(DEVICE)
        self.Cp2_eqs           =  torch.tensor(  eqsdata['Cp2_eqs']  ).float().to(DEVICE)
        self.Cp2_eqs_new       =  torch.tensor(  eqsdata['Cp2_eqs_new']  ).float().to(DEVICE)
        self.Cp2_BC_eqs_new    =  torch.tensor(  eqsdata['Cp2_BC_eqs_new']  ).float().to(DEVICE)
        
        self.Cpforu_BC_eqs     =  torch.tensor(  eqsdata['Cpforu_BC_eqs']  ).float().to(DEVICE)
        self.Cpforu_eqs        =  torch.tensor(  eqsdata['Cpforu_eqs']  ).float().to(DEVICE)
        self.Cu_U0_BC_eqs      =  torch.tensor(  eqsdata['Cu_U0_BC_eqs']  ).float().to(DEVICE)
        self.Cu_U0_eqs         =  torch.tensor(  eqsdata['Cu_U0_eqs']  ).float().to(DEVICE)
        self.Cu_nu_BC_eqs      =  torch.tensor(  eqsdata['Cu_nu_BC_eqs']  ).float().to(DEVICE)
        self.Cu_nu_eqs         =  torch.tensor(  eqsdata['Cu_nu_eqs']  ).float().to(DEVICE)
        self.Dp_eqs_new        =  torch.tensor(  eqsdata['Dp_eqs_new']  ).float().to(DEVICE)
        self.Dp_BC_eqs_new     =  torch.tensor(  eqsdata['Dp_BC_eqs_new']  ).float().to(DEVICE)
        
        self.mse = nn.MSELoss() 
        self.lossfun = nn.MSELoss(reduction='mean')
         
        tResiSample = self.GenerateResiSample(Time_span[0,0],Time_span[0,-1],NResi_Sample)
        
        self.t_Resi_sample = torch.tensor(tResiSample.T, dtype=torch.float32, requires_grad=True).to(DEVICE)
        ####%%self.t_Resi_sample = torch.tensor(self.Time_Labeled, dtype=torch.float32, requires_grad=True)
        
        self.weight =  torch.tensor(weight).float().to(DEVICE) 

        self.network()
        
        self.ls = 0
        self.eqls = 0
        self.valls = 0

        #iteration number
        self.iter = 0
        
        self.optimizer = torch.optim.Adam(itertools.chain(self.netuvp.parameters()), lr=1e-3)

###%%        self.optimizer = torch.optim.LBFGS(itertools.chain(self.netuvp.parameters()),
####%%                                            max_iter=200000, max_eval=80000,
####%%                                             history_size=50, tolerance_grad=1e-05, tolerance_change=0.5 * np.finfo(float).eps,
####%%                                            line_search_fn="strong_wolfe")
        
         
        
    
    def u_net(self,x):
        x = (x-(self.ub+self.lb)/2)/(self.ub-self.lb)*2
        out = self.netuvp(x)
        out = out*self.proj_std + self.proj_mean
        return out

    def GenerateResiSample(self,lb,ub,NResi):
        tResiSample = (lhs(NResi,1))*(ub-lb) +lb
        return tResiSample

    def null(self,x):
        
        return torch.zeros((x.shape[0],1))   
     
    def network(self):
        
        NumNeuron=20

        self.netuvp = nn.Sequential(
            nn.Linear(1, NumNeuron), nn.Tanh(),
            nn.Linear(NumNeuron, NumNeuron), nn.Tanh(),
            nn.Linear(NumNeuron, NumNeuron), nn.Tanh(),
            nn.Linear(NumNeuron, NumNeuron), nn.Tanh(),
            nn.Linear(NumNeuron, NumNeuron), nn.Tanh(),
            nn.Linear(NumNeuron, NumNeuron), nn.Tanh(),
            nn.Linear(NumNeuron, NumNeuron), nn.Tanh(),
            nn.Linear(NumNeuron, NumNeuron), nn.Tanh(),
            nn.Linear(NumNeuron, NumNeuron), nn.Tanh(),
            nn.Linear(NumNeuron, 2*self.Mu+self.Mp))

        self.netuvp.to(DEVICE)
         
          
     
    def loss_NN(self, xlabel, ylabel):
        y_pred    = self.u_net(xlabel)
             
        loss_NN   = self.lossfun((ylabel - self.proj_mean)/self.proj_std, \
                                 (y_pred - self.proj_mean)/self.proj_std )
        return loss_NN
 
    
    def loss_Eqs(self,t,weight=1):
        #lamda = self.u_net(x);
         
        lamda = self.u_net(t)
          
        A = self.Aeqs + self.A_BC_eqs 
        Bu = self.Bu_U0_eqs + self.Bu_U0_BC_eqs + self.Bu_nu_eqs + self.Bu_nu_BC_eqs
        Bpforu = self.Bpforu_eqs + self.Bpforu_BC_eqs
        Cu = self.Cu_nu_eqs + self.Cu_nu_BC_eqs+self.Cu_U0_eqs+self.Cu_U0_BC_eqs
        Cpforu= self.Cpforu_eqs+self.Cpforu_BC_eqs
       
        Ap = self.Apeqs  + self.Ap_BC_eqs + self.Apeqs_div  + self.Ap_BC_eqs_div
        Bp = self.Bp_eqs + self.Bp_BC_eqs + self.Bp_eqs_div + self.Bp_BC_eqs_div
        Dp = self.Dp_eqs_new + self.Dp_BC_eqs_new
        Cp1= self.Cp1_eqs + self.Cp1_BC_eqs + self.Cp1_eqs_div + self.Cp1_BC_eqs_div
        Cp2= self.Cp2_eqs_new + self.Cp2_BC_eqs_new
               
        
        dlamda=torch.zeros_like(lamda[:,0:self.Mu])
        for i in range(self.Mu):
            dlamda[:,i:i+1] = torch.autograd.grad(lamda[:,i:i+1], t, grad_outputs=torch.ones_like(lamda[:,i:i+1]), create_graph=True)[0]   
           
       


        ########## nonlinear term for u #####################################
        
        fx_1   = torch.matmul(lamda[:,None,None,0:self.Mu], A)
        fx_1   = torch.matmul(fx_1,lamda[:,None,0:self.Mu,None])

        OnesMat = torch.ones([lamda.shape[0],1]).to(DEVICE)
         
        
        fx_1   = dlamda + fx_1.view(lamda.shape[0],self.Mu) + torch.matmul(Bpforu,lamda[:,self.Mu:self.Mu+self.Mp,None]).view(lamda.shape[0],self.Mu)  \
                        + torch.matmul(Bu,lamda[:,0:self.Mu,None]).view(lamda.shape[0],self.Mu) \
                        + torch.matmul(OnesMat,Cu)\
                        + torch.matmul(OnesMat,Cpforu) - lamda[:,self.Mu+self.Mp:2*self.Mu+self.Mp]
                   
        ########## nonlinear term for p #####################################
        fx_2   = torch.matmul(lamda[:,None,None,0:self.Mu], Ap)
        fx_2   = torch.matmul(fx_2,lamda[:,None,0:self.Mu,None])
        
        
        ########## including linear term for p #####################################
        
        fx_2  =  fx_2.view(lamda.shape[0],self.Mp)  + torch.matmul(Bp,lamda[:,0:self.Mu,None]).view(lamda.shape[0],self.Mp) \
                     + torch.matmul(Dp,lamda[:,self.Mu:self.Mu+self.Mp,None]).view(lamda.shape[0],self.Mp) \
                     + torch.matmul(OnesMat,Cp1)\
                     + torch.matmul(OnesMat,Cp2) 
           
        
        return self.lossfun(weight*fx_1,  torch.zeros_like(fx_1))+self.lossfun(weight*fx_2,  torch.zeros_like(fx_2))

  
 
    def train(self):
          
        max_epochs = 50000  # Define the maximum number of epochs
        self.max_epochs = max_epochs
        
        tolerance = 1e-4    # Set the tolerance for early stopping

        batch_size_residual = 64  # Example larger batch size for residual data
        self.batch_size_residual = batch_size_residual 
        
        residual_dataset = TensorDataset(self.t_Resi_sample)
        residual_dataloader = DataLoader(residual_dataset, batch_size=batch_size_residual, shuffle=True)
         
        
        self.valls_loss_history = np.zeros((max_epochs, 1))
        self.eqls_loss_history = np.zeros((max_epochs, 1))
         
        
        
# Training loop
  
        for epoch in range(max_epochs):
   
            # Iterate over labeled data
            
            self.optimizer.zero_grad()

            labeled_predictions_predict_loss = self.loss_NN(self.labeled_inputs, self.labeled_outputs)
 
        # Now iterate over several residual batches for each labeled batch
        # Cycle through residuals multiple times if necessary
        
            residual_loss = 0.0
                
            for batch_residual_inputs, in residual_dataloader:

                batch_residual_inputs = batch_residual_inputs.to(DEVICE)
                
               
                fx_loss = self.loss_Eqs(batch_residual_inputs, self.weight)
                residual_loss += fx_loss
                
            self.ls = residual_loss + labeled_predictions_predict_loss
            self.eqls =  residual_loss
            self.valls = labeled_predictions_predict_loss

         
            total_loss = residual_loss + labeled_predictions_predict_loss
            total_loss.backward(retain_graph=True)
            self.optimizer.step()
             
            if not self.iter % 1:
                print('{:} {:0.6f} {:0.6f} {:0.6f}'.format(epoch, self.ls, self.eqls, self.valls))            
              
                 
            self.valls_loss_history[epoch,0] = self.valls.cpu().detach().numpy()
            self.eqls_loss_history[epoch,0] =  self.eqls.cpu().detach().numpy()
 
            if total_loss.item() < tolerance:
                print(f"Early stopping at epoch {epoch} with loss {total_loss.item()}")
                break

        # Backpropagation and optimization step
        
      

#%%
 

from scipy.io import loadmat
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import fsolve, root
import random
import itertools
from torch.utils.data import DataLoader, TensorDataset
from itertools import cycle
  
from numpy import *
from matplotlib import pyplot as plt
import matplotlib.animation as animation
 

from pyDOE import lhs 
 

ResultDir='Results/'
     
TimeseriesFile = 'trainingTimeSeries.mat'
   
dataT = loadmat(TimeseriesFile)
            
         
tmarray_span   =    np.arange(0,30,0.1)
t_test         =    np.ones((1, 1)) 

Mu_input            =   6
Mp_input            =   6
max_epochs          =   50000
NResi_Sample        =   600
Ntraining_Sample    =   30
batch_size_residual =   64
weight              =   1


equationMatrixFile = 'POD_Coeffmatrix_Mu_'+str(Mu_input)+'_Mp_'+str(Mp_input)+'_newPPE.npz'
ResidueTimeseriesFile        = 'ResidueTimeSeries_Mu_'+str(Mu_input)+'_Mp_'+str(Mp_input)+'.mat'
 
pinn = CustomedNet_update_trainingwithClosure(equationMatrixFile,TimeseriesFile,Ntraining_Sample, NResi_Sample,ResidueTimeseriesFile,weight)
 
 

a_test =  np.array(zeros([2*Mu_input+Mp_input,len(tmarray_span)])) 
t_test = torch.tensor(t_test, dtype=torch.float32, requires_grad=True)


Nsnap=len(tmarray_span)
 



modelname=ResultDir+'vortexsheddingNewwithResi'+'_SampleNum_'+str(Ntraining_Sample)+\
          '_ResiSampleNum_'+str(NResi_Sample)+'_Mu_'+str(Mu_input)+'_Mp_'+str(Mp_input)+\
          '_ep'+str(max_epochs)+'_batch'+str(batch_size_residual)+'_weight'+str(weight)+'.pt'

load_models=torch.load(modelname, map_location=torch.device('cpu'))
model_uvp = load_models['model_netuvp']


pinn.netuvp.load_state_dict(model_uvp) 
pinn.netuvp.eval()
 
         
        
k=0

for it in tmarray_span:
    a_out = pinn.u_net(it*t_test)
    a_test[:,k] = a_out.data.cpu().numpy() 
    k=k+1
    print('it='+str(it))
     
    
upTbound=300
 

fig1, axs1 = plt.subplots(Mu_input) 

historyname=ResultDir+'vortexsheddingNewwithResiHistory'+'_SampleNum_'+str(Ntraining_Sample)+\
                      '_ResiSampleNum_'+str(NResi_Sample)+'_Mu_'+str(Mu_input)+'_Mp_'+str(Mp_input)+\
                      '_ep'+str(max_epochs)+'_batch'+str(batch_size_residual)+'_weight'+str(weight)+'.npz'
 

historyData = np.load(historyname)
      

for iplot in range(Mu_input):
    
    axs1[iplot].plot(tmarray_span,a_test[iplot,:]) 
    axs1[iplot].plot(dataT['Time_span'][0,0:upTbound],dataT['ProjectTimeseries_U'][iplot,0:upTbound]);
    axs1[iplot].plot(dataT['Time_span'][0,historyData['SampleIndex']],dataT['ProjectTimeseries_U'][iplot,historyData['SampleIndex']],'+');
 
             
filename1='U_'+'_SampleNum_'+str(Ntraining_Sample)+'_ResiSampleNum_'+str(NResi_Sample)+\
          '_Mu_'+str(Mu_input)+'_Mp_'+str(Mp_input)+\
          '_ep'+str(max_epochs)+'_batch'+str(batch_size_residual)+'_weight'+str(weight)+'.png'
     
     
plt.savefig(filename1, format='png', bbox_inches="tight")


    
fig2, axs2 = plt.subplots(Mp_input) 

for iplot in range(Mp_input):
    
    axs2[iplot].plot(tmarray_span,a_test[Mu_input+iplot,:]) 
    axs2[iplot].plot(dataT['Time_span'][0,0:upTbound],dataT['ProjectTimeseries_P'][iplot,0:upTbound]);
    axs2[iplot].plot(dataT['Time_span'][0,historyData['SampleIndex']],dataT['ProjectTimeseries_P'][iplot,historyData['SampleIndex']],'+');


filename2='P_'+'_SampleNum_'+str(Ntraining_Sample)+'_ResiSampleNum_'+str(NResi_Sample)+\
         '_Mu_'+str(Mu_input)+'_Mp_'+str(Mp_input)+\
         '_ep'+str(max_epochs)+'_batch'+str(batch_size_residual)+'_weight'+str(weight)+'.png'
     
     
plt.savefig(filename2, format='png', bbox_inches="tight")

 
fig4, (ax1, ax2) = plt.subplots(1,2)
ax1.plot(historyData['valls_loss_history']) 
ax2.plot(historyData['eqls_loss_history'])


filename4='history_'+'_SampleNum_'+str(Ntraining_Sample)+'_ResiSampleNum_'+str(NResi_Sample)+'_Mu_'+str(Mu)+'_Mp_'+str(Mp)+\
     '_ep'+str(max_epochs)+'_batch'+str(batch_size_residual)+'_weight'+str(weight)+'.png'
     
     
plt.savefig(filename4, format='png', bbox_inches="tight")

 
#%%
 

from pyDOE import lhs 
 
 
from numpy import *
from matplotlib import pyplot as plt
import matplotlib.animation as animation
from pyDOE import lhs 
from scipy.io import savemat

MuMp_array = [6]
NResi_Sample_array=[150,300,600]
Ntraining_Sample_array = [10,20,30]
weight_array = [0.01,0.1,1]

max_epochs = 50000
batch_size_residual = 64

 
ResultDir='Results/'


for Mui in MuMp_array:
    Mu=Mui
    Mp=Mui
    
    for Ntraining_Sample in Ntraining_Sample_array:
        
        for NResi_Sample in NResi_Sample_array:
            
            for weight in weight_array:
                            
                equationMatrixFile = 'POD_Coeffmatrix_Mu_'+str(Mu)+'_Mp_'+str(Mp)+'_newPPE.npz'
        
                dataT = loadmat(TimeseriesFile)
     
                tmarray_span=np.arange(0,30,0.1)
                t_test = np.ones((1, 1)) 
                a_test =  np.array(zeros([2*Mu+Mp,len(tmarray_span)])) 
            
                t_test = torch.tensor(t_test, dtype=torch.float32, requires_grad=True)
            
                Nsnap=len(tmarray_span)
             
                pinn =  CustomedNet_update_trainingwithClosure(equationMatrixFile,TimeseriesFile,Ntraining_Sample, NResi_Sample,ResidueTimeseriesFile,weight)
              

 
             
                modelname=ResultDir+'vortexsheddingNewwithResi'+'_SampleNum_'+str(Ntraining_Sample)+\
                      '_ResiSampleNum_'+str(NResi_Sample)+'_Mu_'+str(Mu)+'_Mp_'+str(Mp)+\
                     '_ep'+str(max_epochs)+'_batch'+str(batch_size_residual)+'_weight'+str(weight)+'.pt'
              
                load_models=torch.load(modelname, map_location=torch.device('cpu'))
                model_uvp = load_models['model_netuvp']
            
            
                pinn.netuvp.load_state_dict(model_uvp) 
                pinn.netuvp.eval()
                      
                    
                k=0
            
                for it in tmarray_span:
                
                    a_out = pinn.u_net(it*t_test)
                    a_test[:,k] = a_out.data.cpu().numpy() 
                    k=k+1
                    print('it='+str(it))
            
                    

                historyname=ResultDir+'vortexsheddingNewwithResiHistory'+'_SampleNum_'+str(Ntraining_Sample)+\
                            '_ResiSampleNum_'+str(NResi_Sample)+'_Mu_'+str(Mu)+'_Mp_'+str(Mp)+\
                            '_ep'+str(max_epochs)+'_batch'+str(batch_size_residual)+'_weight'+str(weight)+'.npz'
 

                historyData = np.load(historyname)
   

 

                valls_loss_history=historyData['valls_loss_history']
                eqls_loss_history=historyData['eqls_loss_history']
                SampleIndex=historyData['SampleIndex']
            
                mdic={'a_test': a_test,\
                      'valls_loss_history': valls_loss_history,\
                          'eqls_loss_history': eqls_loss_history,\
                              'SampleIndex':SampleIndex}
                
                savefilemat='POD_PINN_'+'_SampleNum_'+str(Ntraining_Sample)+\
                        '_ResiSampleNum_'+str(NResi_Sample)+'_Mu_'+str(Mu)+'_Mp_'+str(Mp)+\
                        '_weight'+str(weight)+'_result.mat'
                        
                savemat(savefilemat, mdic)
                        
            
#%%

################# Plot the Flow Field ############################

from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable


matfilePOD        = '../allPODPINNData_New_V3.mat'
datas = loadmat(matfilePOD)
# data for POD
        
 
ModesU_cell = datas['ModesU_cell'][:,:Mu_input];
ModesP_cell = datas['ModesP_cell'][:,:Mp_input];
U0_cell = datas['U0_cell']; 
P0_cell = datas['P0_cell']; 

Ncell  = (ModesP_cell).shape[0]


plotmodedir='../PODmode_New_V2/' 
xplot=Ofpp.parse_internal_field(plotmodedir+'constant/Cx')
yplot=Ofpp.parse_internal_field(plotmodedir+'constant/Cy')


MoNum,Mallt=a_test.shape

matfileOrg        = 're200fix_validationData.mat'
dataorg = loadmat(matfileOrg)
# data for POD
vel_re200fix_PINN_validation=dataorg['vel_re200fix_PINN_validation']
p_re200fix_PINN_validation=dataorg['p_re200fix_PINN_validation']


u_reconstruct_all=np.matmul(ModesU_cell,a_test[0:Mu_input,:]) 
p_reconstruct_all=np.matmul(ModesP_cell,a_test[Mu_input:Mp_input+Mu_input,:]) 

Nt=p_re200fix_PINN_validation.shape[1]

for it in np.arange(0,Nt,1):
     
    u_reconstruct=U0_cell[:,0]+u_reconstruct_all[:,it]
 

    fig,axs = plt.subplots(nrows=2, ncols=3, figsize=(20, 7))
     
 
    levelsu=np.arange(-1,2,0.1)
    levelsv=np.arange(-1.5,1.5,0.1)
    levels_error=np.arange(0,0.1,0.01)
    
    
    clb=axs[0,0].tricontourf(xplot,yplot,u_reconstruct[0:Ncell] , levelsu, cmap='RdBu_r',extend='both')
    axs[0,0].set_aspect('equal')
    axs[0,0].set_xlim([-1,7]) 
    axs[0,0].set_ylim([-2,2]) 
    axs[0,0].set_xlabel('x/D', fontdict={'family' : 'Times New Roman','style':'italic', 'size':20}) 
    axs[0,0].set_ylabel('y/D', fontdict={'family' : 'Times New Roman', 'style':'italic','size':20}) 
    axs[0,0].tick_params(labelsize=14)
    circle = plt.Circle((0, 0), radius=0.5, fc='silver', zorder=10,
                    edgecolor='k')
    axs[0,0].add_patch(circle)
    divider = make_axes_locatable(axs[0,0])
    cax = divider.append_axes("right", size="5%", pad=0.1)
    cbar = plt.colorbar(clb,orientation="vertical",cax=cax)
    tick_font_size = 12
    cbar.ax.tick_params(labelsize=tick_font_size)

    
    clb2=axs[0,1].tricontourf(xplot,yplot,vel_re200fix_PINN_validation[0:Ncell,it], levelsu, cmap='RdBu_r',extend='both')
    axs[0,1].set_xlim([-1,7]) 
    axs[0,1].set_ylim([-2,2]) 
    axs[0,1].set_aspect('equal')   
    axs[0,1].tick_params(labelsize=14)   
    axs[0,1].set_xlabel('x/D', fontdict={'family' : 'Times New Roman','style':'italic', 'size':20}) 
# axs[1].set_ylabel('y/D', fontdict={'family' : 'Times New Roman', 'size':20}) 
    circle = plt.Circle((0, 0), radius=0.5, fc='silver', zorder=10,
                    edgecolor='k')
    axs[0,1].add_patch(circle)
    axs[0,1].set_yticklabels([])
    divider = make_axes_locatable(axs[0,1])
    cax = divider.append_axes("right", size="5%", pad=0.15)
    cbar = plt.colorbar(clb2,orientation="vertical",cax=cax)
    cbar.ax.tick_params(labelsize=tick_font_size)
    
    
    clb3=axs[0,2].tricontourf(xplot,yplot,abs(vel_re200fix_PINN_validation[0:Ncell,it]-u_reconstruct[0:Ncell]), levels_error, cmap='RdBu_r',extend='both')
    axs[0,2].set_xlim([-1,7]) 
    axs[0,2].set_ylim([-2,2]) 
    axs[0,2].set_aspect('equal')   
    axs[0,2].tick_params(labelsize=16)   
    axs[0,2].set_xlabel('x/D', fontdict={'family' : 'Times New Roman','style':'italic', 'size':20}) 
    # axs[2].set_ylabel('y/D', fontdict={'family' : 'Times New Roman', 'size':20}) 
    circle = plt.Circle((0, 0), radius=0.5, fc='silver', zorder=10,
                        edgecolor='k')
    axs[0,2].add_patch(circle)
    axs[0,2].set_yticklabels([])
    divider = make_axes_locatable(axs[0,2])
    cax = divider.append_axes("right", size="5%", pad=0.15)
    cbar = plt.colorbar(clb3,orientation="vertical",cax=cax)
    cbar.ax.tick_params(labelsize=tick_font_size)     
    # Plot vertical colorbar
     
  
    clb=axs[1,0].tricontourf(xplot,yplot,u_reconstruct[Ncell:Ncell*2] , levelsv, cmap='RdBu_r',extend='both')      
    axs[1,0].set_aspect('equal')
    axs[1,0].set_xlim([-1,7]) 
    axs[1,0].set_ylim([-2,2]) 
    axs[1,0].set_xlabel('x/D', fontdict={'family' : 'Times New Roman','style':'italic', 'size':20}) 
    axs[1,0].set_ylabel('y/D', fontdict={'family' : 'Times New Roman', 'style':'italic','size':20}) 
    axs[1,0].tick_params(labelsize=14)
    circle = plt.Circle((0, 0), radius=0.5, fc='silver', zorder=10,
                    edgecolor='k')
    axs[1,0].add_patch(circle)
    divider = make_axes_locatable(axs[1,0])
    cax = divider.append_axes("right", size="5%", pad=0.1)
    cbar = plt.colorbar(clb,orientation="vertical",cax=cax)
    tick_font_size = 12
    cbar.ax.tick_params(labelsize=tick_font_size)
 
    
 
    clb2=axs[1,1].tricontourf(xplot,yplot,vel_re200fix_PINN_validation[Ncell:Ncell*2,it], levelsv, cmap='RdBu_r',extend='both')
    axs[1,1].set_xlim([-1,7]) 
    axs[1,1].set_ylim([-2,2]) 
    axs[1,1].set_aspect('equal')   
    axs[1,1].tick_params(labelsize=14)   
    axs[1,1].set_xlabel('x/D', fontdict={'family' : 'Times New Roman','style':'italic', 'size':20}) 
# axs[1].set_ylabel('y/D', fontdict={'family' : 'Times New Roman', 'size':20}) 
    circle = plt.Circle((0, 0), radius=0.5, fc='silver', zorder=10,
                    edgecolor='k')
    axs[1,1].add_patch(circle)
    axs[1,1].set_yticklabels([])
    divider = make_axes_locatable(axs[1,1])
    cax = divider.append_axes("right", size="5%", pad=0.15)
    cbar = plt.colorbar(clb2,orientation="vertical",cax=cax)     
    cbar.ax.tick_params(labelsize=tick_font_size)
     
    clb3=axs[1,2].tricontourf(xplot,yplot,abs(vel_re200fix_PINN_validation[Ncell:2*Ncell,it]-u_reconstruct[Ncell:2*Ncell]), levels_error, cmap='RdBu_r',extend='both')
    axs[1,2].set_xlim([-1,7]) 
    axs[1,2].set_ylim([-2,2]) 
    axs[1,2].set_aspect('equal')   
    axs[1,2].tick_params(labelsize=16)   
    axs[1,2].set_xlabel('x/D', fontdict={'family' : 'Times New Roman','style':'italic', 'size':20}) 
    # axs[2].set_ylabel('y/D', fontdict={'family' : 'Times New Roman', 'size':20}) 
    circle = plt.Circle((0, 0), radius=0.5, fc='silver', zorder=10,
                        edgecolor='k')
    axs[1,2].add_patch(circle)
    axs[1,2].set_yticklabels([])
    divider = make_axes_locatable(axs[1,2])
    cax = divider.append_axes("right", size="5%", pad=0.15)
    cbar = plt.colorbar(clb3,orientation="vertical",cax=cax)  
    cbar.ax.tick_params(labelsize=tick_font_size)
      
    filename='Results_FlowFields/'+'FlowField_'+str(it)+'.png'
    plt.savefig(filename, format='png', bbox_inches="tight")
    plt.close()
 

 
#%%         

 