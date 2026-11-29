"""BTL02 - Nhận diện cảm xúc khuôn mặt trên FER2013 (môn Học sâu, ĐH Sài Gòn)

File: src/figures.py
Người phụ trách: Đường Minh Đức (3123580010)
Nội dung: Vẽ hình cho báo cáo: phân bố nhãn, ảnh mẫu, đường học, ma trận nhầm lẫn,
          ảnh đúng/sai và bộ lọc của lớp tích chập cuối.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, PercentFormatter
from matplotlib.cm import ScalarMappable
from torch import nn
from common import FIGURES, LABELS, ROOT, RUNS, SELECTION, SPLITS, TABLES, read_csv, read_json, save_json, write_csv
from src.data import split
from src.evaluation import load_selected

NAVY, TEAL, GOLD = "#224563", "#087569", "#A35C1C"
RUST = "#AF4D32"
plt.rcParams.update({"font.family":["Times New Roman", "DejaVu Serif"], "axes.spines.top":False, "axes.spines.right":False,
                     "axes.labelcolor":"black","xtick.color":"black","ytick.color":"black",
                     "axes.titleweight":"bold", "font.size":10, "savefig.facecolor":"white"})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES/f"{name}.png", dpi=180, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def data_figures():
    rows = read_csv(TABLES/"distribution.csv")
    fig, ax = plt.subplots(figsize=(8.2,2.9),layout="constrained")
    y = np.arange(len(LABELS))
    for i,(s,color) in enumerate(zip(SPLITS,(NAVY,TEAL,GOLD))):
        vals = np.array([int(r[s]) for r in rows])
        ax.bar(y + (i-1)*.24, 100*vals/vals.sum(), .23, label=s, color=color)
    ax.set_xticks(y, LABELS)
    ax.set_ylabel("Tỉ lệ trong từng tập (%)")
    fig.legend(*ax.get_legend_handles_labels(), ncols=3, frameon=False, loc="outside upper center")
    ax.set_axisbelow(True)
    ax.grid(axis="y",alpha=.2)
    save(fig,"distribution")
    images,labels,ids=split("Training")
    rng=np.random.default_rng(2026)
    fig,axes=plt.subplots(2,len(LABELS),figsize=(8.4,2.6),layout="constrained")
    samples=[]
    for k,name in enumerate(LABELS):
        select=rng.choice(np.flatnonzero(labels.numpy()==k),size=2,replace=False)
        for n,idx in enumerate(select):
            ax=axes[n,k]
            ax.imshow(images[idx,0],cmap="gray",vmin=0,vmax=255,interpolation="nearest")
            ax.axis("off")
            if n==0:
                ax.set_title(name,fontsize=11)
            samples.append(dict(row=n+1,column=k+1,split="Training",csv_row=int(ids[idx]),label=name))
    save(fig,"samples")
    write_csv(TABLES/"samples.csv",samples)


def learning_curves(selection):
    candidates=selection["candidates"]
    for metric, ylabel in (("loss","Cross-entropy"),("acc","Accuracy")):
        fig,axes=plt.subplots(2,2,figsize=(8.6,5.4),sharey=True,layout="constrained")
        for ax,entry in zip(axes.flat,candidates):
            r=read_csv(RUNS/entry["run_id"]/"epochs.csv")
            ep=[int(p["epoch"]) for p in r]
            for split_id,title,color in (("train","Training",NAVY),("val","PublicTest",TEAL)):
                ax.plot(ep,[float(p[f"{split_id}_{metric}"]) for p in r],marker="o",ms=3.7,lw=1.8,
                        label=title,color=color)
            best=entry["epoch"]
            val=float(r[best-1][f"val_{metric}"])
            ax.scatter([best],[val],s=72,color=GOLD,marker="*",zorder=4,label="Epoch chọn")
            ax.set_title(entry["code"],loc="left")
            ax.set_xlabel("Epoch")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
            ax.grid(alpha=.22)
            if metric=="acc":
                ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        for ax in axes[:,0]:
            ax.set_ylabel(ylabel)
        handles, labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="outside upper center",ncols=3,frameon=False)
        save(fig,f"learning_{metric}")


def confusion_figure(cm):
    fig,ax=plt.subplots(figsize=(6.7,4.5),layout="constrained")
    im=ax.imshow(cm,cmap="Blues",vmin=0,vmax=max(1,cm.max()))
    ax.set_xticks(range(7),LABELS,rotation=24,ha="right")
    ax.set_yticks(range(7),LABELS)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thật")
    for i,j in np.ndindex(cm.shape):
        ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=10,
                color="white" if cm[i,j] > .56*cm.max() else "#132C40")
    fig.colorbar(im,ax=ax,shrink=.82,label="Số ảnh")
    save(fig,"confusion")


def example_figure(cm,records):
    raw,truths,ids=split("PrivateTest")
    pairs=sorted(((int(cm[i,j]),i,j) for i,j in np.ndindex(cm.shape) if i!=j and cm[i,j]>0),
                 key=lambda z:(-z[0],z[1],z[2]))
    write_csv(TABLES/"confused_pairs.csv",[dict(true_label=LABELS[i],pred_label=LABELS[j],count=n,
                                    support=int(cm[i].sum()),share_of_true=n/int(cm[i].sum())) for n,i,j in pairs])
    selected=[]
    # Lấy 4 hướng nhầm lớn nhất; hàng trên là một ảnh đoán đúng của cùng nhãn thật, hàng dưới là ảnh bị nhầm.
    chosen_ids=set()
    for col,(n,i,j) in enumerate(pairs[:4]):
        for row,guess in enumerate((i,j)):
            candidates=[r for r in records if int(r["true_id"])==i and int(r["pred_id"])==guess and int(r["private_index"]) not in chosen_ids]
            if not candidates:
                candidates=[r for r in records if int(r["correct"])==int(row==0) and int(r["private_index"]) not in chosen_ids]
            if not candidates:
                continue
            r=candidates[0].copy()
            idx=int(r["private_index"])
            assert int(ids[idx])==int(r["csv_row"]) and int(truths[idx])==int(r["true_id"])
            chosen_ids.add(idx)
            selected.append(dict(row=row+1,column=col+1,**r))
    fig,axes=plt.subplots(2,4,figsize=(8.2,4.0),layout="constrained")
    for ax in axes.flat:
        ax.set_axis_off()
    for r in selected:
        ax=axes[r["row"]-1,r["column"]-1]
        ax.imshow(raw[int(r["private_index"]),0],cmap="gray",vmin=0,vmax=255,interpolation="nearest")
        ax.set_title(f"{r['true_label']} → {r['pred_label']}\nDòng {r['csv_row']}",fontsize=10,
                     color="black")
    write_csv(TABLES/"examples.csv",selected)
    save(fig,"examples")


# Bộ lọc lớp Conv2d cuối: với mỗi kênh ra, hiện lát kênh vào có tổng bình phương trọng số lớn nhất.
def filter_figure(model):
    name,layer=[(name,m) for name,m in model.named_modules() if isinstance(m,nn.Conv2d)][-1]
    w=layer.weight.detach().cpu().numpy()
    norms=(w*w).sum(axis=(2,3))
    channels=norms.argmax(axis=1)
    kernels=w[np.arange(w.shape[0]),channels]
    scale=float(np.abs(kernels).max())
    bounds=Normalize(vmin=-max(scale,1e-8),vmax=max(scale,1e-8))
    cm="RdBu_r"
    nview=min(12,len(kernels))
    fig,axes=plt.subplots(2,6,figsize=(8.6,3.45),layout="constrained")
    for k,ax in enumerate(axes.flat):
        ax.set_axis_off()
        if k<nview:
            ax.imshow(kernels[k],cmap=cm,norm=bounds,interpolation="nearest")
            ax.set_title(f"f{k} · c{channels[k]}",fontsize=10)
    fig.colorbar(ScalarMappable(norm=bounds,cmap=cm),ax=axes.ravel().tolist(),shrink=.78,label="Trọng số")
    save(fig,"filters")
    cols=16 if len(kernels)>64 else 8
    rows=int(np.ceil(len(kernels)/cols))
    h,k=w.shape[2:]
    mosaic=np.full((rows*(h+1)-1,cols*(k+1)-1),np.nan)
    for idx,kernel in enumerate(kernels):
        y,x=divmod(idx,cols)
        mosaic[y*(h+1):y*(h+1)+h,x*(k+1):x*(k+1)+k]=kernel
    fig,ax=plt.subplots(figsize=(8,max(4,rows/cols*7)),layout="constrained")
    im=ax.imshow(mosaic,cmap=cm,norm=bounds,interpolation="nearest")
    ax.set_axis_off()
    fig.colorbar(im,ax=ax,shrink=.75,label="Trọng số")
    save(fig,"filters_all")
    write_csv(TABLES/"filter_channels.csv",[dict(output=i,input=int(c),squared_l2=float(norms[i,c])) for i,c in enumerate(channels)])
    save_json(ROOT/"results/filters.json",dict(layer=name,shape=list(w.shape),first_shown=nview,
              rule="One input channel per output, maximum sum of squared kernel weights; tie: smaller index.",
              vmax=scale,atlas_columns=cols,atlas_order="row-major, zero-based"))


def make_figures():
    model,_,selection=load_selected()
    current=read_json(ROOT/"results/private/metrics.json")
    if current["checkpoint_sha256"]!=selection["winner"]["checkpoint_sha256"]:
        raise ValueError("Re-evaluate the selected checkpoint first")
    data_figures()
    learning_curves(selection)
    rows=read_csv(ROOT/"results/private/confusion.csv")
    if [r["true_label"] for r in rows]!=list(LABELS):
        raise ValueError("Unexpected class order")
    cm=np.asarray([[int(r[k]) for k in LABELS] for r in rows])
    confusion_figure(cm)
    example_figure(cm,read_csv(ROOT/"results/private/predictions.csv"))
    filter_figure(model)
    print("Figures and source tables:",FIGURES,flush=True)
