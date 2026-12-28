"""Equivalent FP32 convolution implementation for separable 3-D kernels."""
from torch import nn
from torch.nn import functional as F

class SliceConv(nn.Module):
    def __init__(self,source):
        super().__init__()
        self.conv=source

    def forward(self,x):
        c=self.conv
        b,cin,t,h,w=x.shape
        kt,kh,kw=c.kernel_size
        if kt==1 and c.stride[0]==1 and c.padding[0]==0:
            plane=x.transpose(1,2).reshape(b*t,cin,h,w)
            out=F.conv2d(plane,c.weight[:,:,0],c.bias,c.stride[1:],c.padding[1:],c.dilation[1:],c.groups)
            return out.reshape(b,t,*out.shape[1:]).transpose(1,2).contiguous()
        if kh==kw==1 and c.stride[1:]==(1,1) and c.padding[1:]==(0,0):
            out=F.conv2d(x.reshape(b,cin,t,h*w),c.weight[:,:,:,:,0],c.bias,
                         (c.stride[0],1),(c.padding[0],0),(c.dilation[0],1),c.groups)
            return out.reshape(b,c.out_channels,out.shape[2],h,w)
        return c(x)

def convert(model):
    for name,child in tuple(model.named_children()):
        if isinstance(child,nn.Conv3d) and (child.kernel_size[0]==1 or child.kernel_size[1:]==(1,1)):
            setattr(model,name,SliceConv(child))
        else:
            convert(child)
    return model
