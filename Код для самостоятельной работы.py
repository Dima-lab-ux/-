import sys, pathlib, urllib.request, json, random, copy, time
sys.dont_write_bytecode = True
sys.path.insert(0, r'C:\University\ИАД\ОМО\.venv\Lib\site-packages')
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score

OUT=pathlib.Path(r'C:\University\Tests\1\Эксперимент_нейросети')
OUT.mkdir(exist_ok=True)
URL='https://archive.ics.uci.edu/static/public/373/data.csv'
data=urllib.request.urlopen(URL,timeout=60).read()
(OUT/'drug_consumption_uci.csv').write_bytes(data)
df=pd.read_csv(OUT/'drug_consumption_uci.csv')
df=df[df['semer']=='CL0'].copy()
features=['age','gender','education','country','ethnicity','nscore','escore','oscore','ascore','cscore','impuslive','ss']
demographic=features[:5]
y=df['cannabis'].isin(['CL2','CL3','CL4','CL5','CL6']).astype(int).to_numpy()
torch.set_num_threads(1)
class MLP(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(n,16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,x): return self.net(x).squeeze(-1)
class TabTransformer(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.weight=nn.Parameter(torch.randn(n,16)*0.1)
        self.bias=nn.Parameter(torch.zeros(n,16))
        self.cls=nn.Parameter(torch.zeros(1,1,16))
        layer=nn.TransformerEncoderLayer(d_model=16,nhead=4,dim_feedforward=32,dropout=0.1,batch_first=True,activation='gelu',norm_first=False)
        self.enc=nn.TransformerEncoder(layer,1,enable_nested_tensor=False)
        self.head=nn.Linear(16,1)
    def forward(self,x):
        tok=x.unsqueeze(-1)*self.weight.unsqueeze(0)+self.bias.unsqueeze(0)
        tok=torch.cat([self.cls.expand(x.shape[0],-1,-1),tok],dim=1)
        return self.head(self.enc(tok)[:,0,:]).squeeze(-1)

def run(cols, seed, kind):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    ids=np.arange(len(y))
    tr,te=train_test_split(ids,test_size=.20,stratify=y,random_state=seed)
    tr,va=train_test_split(tr,test_size=.25,stratify=y[tr],random_state=seed)
    sc=StandardScaler().fit(df.iloc[tr][cols].to_numpy(dtype=float))
    arr=sc.transform(df[cols].to_numpy(dtype=float)).astype('float32')
    X=torch.from_numpy(arr); Y=torch.tensor(y,dtype=torch.float32)
    model=MLP(len(cols)) if kind=='MLP' else TabTransformer(len(cols))
    opt=torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=0.001)
    criterion=nn.BCEWithLogitsLoss()
    best=float('inf'); state=None; wait=0; best_epoch=0
    for epoch in range(1,101):
        model.train()
        order=np.random.permutation(tr)
        for indices in np.array_split(order,max(1,int(np.ceil(len(order)/64)))):
            opt.zero_grad(); loss=criterion(model(X[indices]),Y[indices]); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        model.eval()
        with torch.no_grad(): val=float(criterion(model(X[va]),Y[va]))
        if val < best-0.0001:
            best=val; state=copy.deepcopy(model.state_dict()); wait=0; best_epoch=epoch
        else: wait+=1
        if wait>=12: break
    model.load_state_dict(state); model.eval()
    with torch.no_grad(): prob=torch.sigmoid(model(X[te])).numpy()
    pred=(prob>=.5).astype(int); yt=y[te]
    return dict(seed=seed, model=kind, features=len(cols), auc=roc_auc_score(yt,prob), accuracy=accuracy_score(yt,pred), f1=f1_score(yt,pred), precision=precision_score(yt,pred), recall=recall_score(yt,pred), epoch=best_epoch, parameters=sum(p.numel() for p in model.parameters()), train=len(tr),validation=len(va),test=len(te), positives=int(y.sum()),total=len(y))

rows=[]
for cols in (demographic,features):
    for seed in (11,23,42):
        for kind in ('MLP','Transformer'):
            r=run(cols,seed,kind); rows.append(r); print(json.dumps(r),flush=True)
result=pd.DataFrame(rows); result.to_csv(OUT/'results.csv',index=False)
summary=result.groupby(['features','model'],sort=True)[['auc','accuracy','f1','precision','recall']].agg(['mean','std'])
print(summary.to_string(),flush=True)
print('COMPLETE',OUT,flush=True)