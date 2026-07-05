Mu=2;
Mp=2; 
Ntraining_Sample=10;
NResi_Sample=150;
weight=1;

savematname=['POD_PINN__SampleNum_',num2str(Ntraining_Sample),...
            '_ResiSampleNum_',num2str(NResi_Sample),'_Mu_',num2str(Mu),'_Mp_',num2str(Mp),...
            '_weight',num2str(weight),'_result.mat'];

load(savematname);

amplitudeU_predict=a_test(1:Mu,:);
amplitudeP_predict=a_test(Mu+1:Mu+Mp,:);

[mn,Nt]=size(amplitudeU_predict);

dt_predict=0.1;
Time_span_predict=(0:1:Nt-1)*dt_predict;



figure(1)
t = tiledlayout(Mu, 1, "TileSpacing", "tight");
for iplot=1:Mu-1
 
    nexttile  
    plot(Time_span,ProjectTimeseries_U(iplot,:),'k-','LineWidth',2.5)
    hold on
    plot(Time_span_predict,amplitudeU_predict(iplot,:),'r--','LineWidth',2.5)
    hold on
    plot(Time_span(SampleIndex+1),ProjectTimeseries_U(iplot,SampleIndex+1),...
        'g+','LineWidth',2.5,'MarkerSize',12)
       
    xlim([0 Time_span_predict(end)]);
    txta = ['\ita_{',num2str(iplot),'}'];
    ylabel(txta,'FontName','Times New Roman','FontSize',24)
    set(gca,'FontName','Times New Roman','FontSize',24,'XTickLabel',[])
    box on;
    set(gca,'linewidth',2)

end
iplot=Mu;
nexttile  
plot(Time_span,ProjectTimeseries_U(iplot,:),'k-','LineWidth',2.5)
hold on
plot(Time_span_predict,amplitudeU_predict(iplot,:),'r--','LineWidth',2.5)
hold on
plot(Time_span(SampleIndex+1),ProjectTimeseries_U(iplot,SampleIndex+1),...
    'g+','LineWidth',2.5,'MarkerSize',12)
   
xlim([0 Time_span_predict(end)]);
txta = ['\ita_{',num2str(iplot),'}'];
ylabel(txta,'FontName','Times New Roman','FontSize',24)
set(gca,'FontName','Times New Roman','FontSize',24)
box on;
set(gca,'linewidth',2)
xlabel('\ittU/D','FontName','Times New Roman','FontSize',24)

set(gcf,'position',[10,10,800,1000])


figure(2)
t = tiledlayout(Mp, 1, "TileSpacing", "tight");
for iplot=1:Mp-1
 
    nexttile  
    plot(Time_span,ProjectTimeseries_P(iplot,:),'k-','LineWidth',2.5)
    hold on
    plot(Time_span_predict,amplitudeP_predict(iplot,:),'r--','LineWidth',2.5)
    hold on
    plot(Time_span(SampleIndex+1),ProjectTimeseries_P(iplot,SampleIndex+1),...
        'g+','LineWidth',2.5,'MarkerSize',12)
       
    xlim([0 Time_span_predict(end)])
    txta = ['\itb_{',num2str(iplot),'}'];
    ylabel(txta,'FontName','Times New Roman','FontSize',24)
    set(gca,'FontName','Times New Roman','FontSize',24,'XTickLabel',[])
    box on;
    set(gca,'linewidth',2)
    
end

iplot=Mp;
nexttile  
plot(Time_span,ProjectTimeseries_P(iplot,:),'k-','LineWidth',2.5)
hold on
plot(Time_span_predict,amplitudeP_predict(iplot,:),'r--','LineWidth',2.5)
hold on
plot(Time_span(SampleIndex+1),ProjectTimeseries_P(iplot,SampleIndex+1),...
    'g+','LineWidth',2.5,'MarkerSize',12)
   
xlim([0 Time_span_predict(end)])
txta = ['\itb_{',num2str(iplot),'}'];
ylabel(txta,'FontName','Times New Roman','FontSize',24)
set(gca,'FontName','Times New Roman','FontSize',24)
box on;
set(gca,'linewidth',2)

xlabel('\ittU/D','FontName','Times New Roman','FontSize',24)
set(gcf,'position',[10,10,800,800])


%%
  
Ntraining_Sample=30;
NResi_Sample=600;
Mu=6;
Mp=6;
weight=1;

savematname=['POD_PINN__SampleNum_',num2str(Ntraining_Sample),...
            '_ResiSampleNum_',num2str(NResi_Sample),'_Mu_',num2str(Mu),'_Mp_',num2str(Mp),...
            '_weight',num2str(weight),'_result.mat'];

load(savematname);

amplitudeU_predict=a_test(1:Mu,:);
amplitudeP_predict=a_test(Mu+1:Mu+Mp,:);

if (weight==1)
    weighttext='weight1';
end
if (weight==0.1)
    weighttext='weight0p1';
end
if (weight==0.01)
    weighttext='weight0p01';
end
 
 
modei=(0:1:Mp);

xBC_mode=[];
yBC_mode=[];
pressureBC_mode=[];

for im=1:1:length(modei)
    filename=['../PODmode_New_V2/pressuremode/postProcessing/sampleDict/',num2str(modei(im)),'/p_cylinder_wall.raw'];
    [x,y,z,datavalue]=readBCdata(filename);
    xBC_mode=[xBC_mode x];
    yBC_mode=[yBC_mode y];
    pressureBC_mode=[pressureBC_mode datavalue];
end

nxBC_mode=xBC_mode/0.5;
nyBC_mode=yBC_mode/0.5;

[NBC,nm]=size(xBC_mode);

Fxmode_pressure=sum(pressureBC_mode.*nxBC_mode*2*pi*0.5/NBC*0.1,1);
Fymode_pressure=sum(pressureBC_mode.*nyBC_mode*2*pi*0.5/NBC*0.1,1);
 
 
pressureforce_x_predict=Fxmode_pressure(1)+Fxmode_pressure(2:end)*amplitudeP_predict; 
pressureforce_y_predict=Fymode_pressure(1)+Fymode_pressure(2:end)*amplitudeP_predict; 

excutetext1=['pressureFx_predict_',num2str(Ntraining_Sample),...
                              '_ResiNum_',num2str(NResi_Sample),'_Mu_',num2str(Mu),'_Mp_',num2str(Mp),...
                              '_',weighttext,'=pressureforce_x_predict;'];

excutetext2=['pressureFy_predict_',num2str(Ntraining_Sample),...
                              '_ResiNum_',num2str(NResi_Sample),'_Mu_',num2str(Mu),'_Mp_',num2str(Mp),...
                              '_',weighttext,'=pressureforce_y_predict;'];
eval(excutetext1);
eval(excutetext2);


%%
 
figure(3)
plot(TimeRead_org-TimeRead_org(1),PressurexRead_org/1.225/(0.5*0.1),'k-','LineWidth',2.5);
hold on
plot(Time_span_predict,-pressureFx_predict_10_ResiNum_150_Mu_2_Mp_2_weight1/(0.5*0.1),'r--','LineWidth',2.5)
hold on
plot(Time_span_predict,-pressureFx_predict_20_ResiNum_600_Mu_4_Mp_4_weight1/(0.5*0.1),'b--','LineWidth',2.5)
hold on
plot(Time_span_predict(1:4:end),-pressureFx_predict_30_ResiNum_600_Mu_6_Mp_6_weight1(1:4:end)/(0.5*0.1),'g:','LineWidth',2.5)
xlim([0 Time_span_predict(end)])
xlabel('\ittU/D','FontName','Times New Roman','FontSize',24)
ylabel('\itF_{px}','FontName','Times New Roman','FontSize',24)
set(gca,'FontName','Times New Roman','FontSize',24)
box on;
set(gca,'linewidth',2)
set(gcf,'position',[10,10,600,400])


%%
figure(4)
plot(TimeRead_org-TimeRead_org(1),PressureyRead_org/1.225/(0.5*0.1),'k-','LineWidth',2.5);
hold on
plot(Time_span_predict,-pressureFy_predict_10_ResiNum_150_Mu_2_Mp_2_weight1/(0.5*0.1),'r--','LineWidth',2.5)
hold on
plot(Time_span_predict,-pressureFy_predict_20_ResiNum_600_Mu_4_Mp_4_weight1/(0.5*0.1),'b--','LineWidth',2.5)
hold on
plot(Time_span_predict(1:2:end),-pressureFy_predict_30_ResiNum_600_Mu_6_Mp_6_weight1(1:2:end)/(0.5*0.1),'g:','LineWidth',2.5)

xlim([0 Time_span_predict(end)])
xlabel('\ittU/D','FontName','Times New Roman','FontSize',24)
ylabel('\itF_{py}','FontName','Times New Roman','FontSize',24)
set(gca,'FontName','Times New Roman','FontSize',24)
box on;
set(gca,'linewidth',2)
set(gcf,'position',[10,10,600,400])



%%




%%

Ntraining_Sample=10;
NResi_Sample=150;
Mu=2;
Mp=2;
weight=1;


fname='../PODmode_New_V2/postProcessing/forcesIncompressible(patches=(cylinder1))/10/force.dat';
% First do a very quick line count to pre-allocate arrays
fid = fopen(fname, 'r');

dataRaw = textscan(fid, '%f (%f %f %f) (%f %f %f) (%f %f %f)',...
    'CommentStyle', '#');
data = cell2mat(dataRaw);
 
visxMode=data(1:Mu+1,8)/1.225;
visyMode=data(1:Mu+1,9)/1.225;
 
fclose(fid);
 

savematname=['POD_PINN__SampleNum_',num2str(Ntraining_Sample),...
            '_ResiSampleNum_',num2str(NResi_Sample),'_Mu_',num2str(Mu),'_Mp_',num2str(Mp),...
            '_weight',num2str(weight),'_result.mat'];

load(savematname);

amplitudeU_predict=a_test(1:Mu,:);
amplitudeP_predict=a_test(Mu+1:Mu+Mp,:);

if (weight==1)
    weighttext='weight1';
end
if (weight==0.1)
    weighttext='weight0p1';
end
if (weight==0.01)
    weighttext='weight0p01';
end
 
  
 
viscousforce_x_predict=visxMode(1)+visxMode(2:end)'*amplitudeU_predict; 
viscousforce_y_predict=visyMode(1)+visyMode(2:end)'*amplitudeU_predict; 

excutetext1=['viscousFx_predict_',num2str(Ntraining_Sample),...
                              '_ResiNum_',num2str(NResi_Sample),'_Mu_',num2str(Mu),'_Mp_',num2str(Mp),...
                              '_',weighttext,'=viscousforce_x_predict;'];

excutetext2=['viscousFy_predict_',num2str(Ntraining_Sample),...
                              '_ResiNum_',num2str(NResi_Sample),'_Mu_',num2str(Mu),'_Mp_',num2str(Mp),...
                              '_',weighttext,'=viscousforce_y_predict;'];
eval(excutetext1);
eval(excutetext2);



%%
 
figure(3)
plot(TimeRead_org-TimeRead_org(1),VisxRead_org/1.225/(0.5*0.1),'k-','LineWidth',2.5);
hold on
plot(Time_span_predict,viscousFx_predict_10_ResiNum_150_Mu_2_Mp_2_weight1/(0.5*0.1),'r--','LineWidth',2.5)
hold on
plot(Time_span_predict,viscousFx_predict_20_ResiNum_600_Mu_4_Mp_4_weight1/(0.5*0.1),'b--','LineWidth',2.5)
hold on
plot(Time_span_predict(1:4:end),viscousFx_predict_30_ResiNum_600_Mu_6_Mp_6_weight1(1:4:end)/(0.5*0.1),'g:','LineWidth',2.5)
xlim([0 Time_span_predict(end)])
xlabel('\ittU/D','FontName','Times New Roman','FontSize',24)
ylabel('\itF_{visx}','FontName','Times New Roman','FontSize',24)
set(gca,'FontName','Times New Roman','FontSize',24)
box on;
set(gca,'linewidth',2)
set(gcf,'position',[10,10,600,400])

 
figure(4)
plot(TimeRead_org-TimeRead_org(1),VisyRead_org/1.225/(0.5*0.1),'k-','LineWidth',2.5);
hold on
plot(Time_span_predict,viscousFy_predict_10_ResiNum_150_Mu_2_Mp_2_weight1/(0.5*0.1),'r--','LineWidth',2.5)
hold on
plot(Time_span_predict,viscousFy_predict_20_ResiNum_600_Mu_4_Mp_4_weight1/(0.5*0.1),'b--','LineWidth',2.5)
hold on
plot(Time_span_predict(1:2:end),viscousFy_predict_30_ResiNum_600_Mu_6_Mp_6_weight1(1:2:end)/(0.5*0.1),'g:','LineWidth',2.5)

xlim([0 Time_span_predict(end)])
xlabel('\ittU/D','FontName','Times New Roman','FontSize',24)
ylabel('\itF_{visy}','FontName','Times New Roman','FontSize',24)
set(gca,'FontName','Times New Roman','FontSize',24)
box on;
set(gca,'linewidth',2)
set(gcf,'position',[10,10,600,400])

