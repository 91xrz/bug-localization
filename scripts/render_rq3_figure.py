"""Render the numerical SVG to vector PDF and high-resolution PNG using Linux librsvg and Cairo."""
from ctypes import CDLL, POINTER, c_double, c_char_p, c_int, c_void_p
import os
import sys
from pathlib import Path
from xml.etree import ElementTree

path = (Path(sys.argv[1]) if len(sys.argv) == 2 else
        Path(__file__).resolve().parents[1]/'results/rq3-supplement/validation-heatmap.svg')
svg = ElementTree.parse(path).getroot()
width,height = int(svg.attrib['width']),int(svg.attrib['height'])
lib = CDLL('librsvg-2.so.2')
cairo = CDLL('libcairo.so.2')
ptr = c_void_p


def bind(library,name,result,*args):
    func = getattr(library,name)
    func.restype,func.argtypes = result,args
    return func


doc = bind(lib,'rsvg_handle_new_from_file',ptr,c_char_p,ptr)(os.fsencode(path),None)
if not doc:
    raise RuntimeError('Failed to read the development SVG')
draw = bind(lib,'rsvg_handle_render_document',c_int,ptr,ptr,POINTER(c_double),ptr)
for suffix,scale in (('.png',3),('.pdf',.72)):
    dest = os.fsencode(path.with_suffix(suffix))
    if suffix=='.pdf':
        surface = bind(cairo,'cairo_pdf_surface_create',ptr,c_char_p,c_double,c_double)(
            dest,width*scale,height*scale)
        # Omit the automatic creation date for repeatable downloads.
        bind(cairo,'cairo_pdf_surface_set_metadata',None,ptr,c_int,c_char_p)(surface,5,b'')
    else:
        surface = bind(cairo,'cairo_image_surface_create',ptr,c_int,c_int,c_int)(0,width*scale,height*scale)
    context = bind(cairo,'cairo_create',ptr,ptr)(surface)
    try:
        view = (c_double*4)(0,0,width*scale,height*scale)
        if not draw(doc,context,view,None):
            raise RuntimeError('Failed to draw SVG')
        if suffix=='.png' and bind(cairo,'cairo_surface_write_to_png',c_int,ptr,c_char_p)(surface,dest):
            raise RuntimeError('Failed to write PNG')
        bind(cairo,'cairo_surface_finish',None,ptr)(surface)
        if bind(cairo,'cairo_surface_status',c_int,ptr)(surface):
            raise RuntimeError('Failed to finish output surface')
        print(os.fsdecode(dest))
    finally:
        bind(cairo,'cairo_destroy',None,ptr)(context)
        bind(cairo,'cairo_surface_destroy',None,ptr)(surface)
bind(lib,'g_object_unref',None,ptr)(doc)
