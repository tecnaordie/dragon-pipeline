import sys
from PIL import Image
d,out,cols,sz=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])
names=sys.argv[5:]
ims=[Image.open(f'{d}/{n}.png').convert('RGB') for n in names]
ims=[i.resize((sz,int(sz*i.height/i.width))) for i in ims]
rows=(len(ims)+cols-1)//cols; h=max(i.height for i in ims)
S=Image.new('RGB',(cols*sz,rows*h),'white')
for k,i in enumerate(ims): S.paste(i,((k%cols)*sz,(k//cols)*h))
S.save(out)
