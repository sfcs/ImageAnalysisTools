#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: clatterbucksosf
"""

from PIL import Image, ImageTk
import os
import numpy as np
import sys
from skimage import io
from tkinter import Tk, Canvas, filedialog, simpledialog

#----------------------------------------------------------------------

class ClassifyPopper():
    
    #----------------
    def __init__(self, main):
        
        pwd = os.getcwd()
        self.folder = filedialog.askdirectory(initialdir=pwd,
                                              title='Please select a directory to process')
        
        self.color = simpledialog.askinteger("Input", "Which channel?",
                                     parent=main,
                                     minvalue=0, maxvalue=3, initialvalue=1)
        
        # Ask the user to select a single file name for saving.
        self.saveto = filedialog.asksaveasfilename(parent=main,
                                      initialdir=pwd,
                                      initialfile='image_keywords.txt',
                                      title="Please select a file name for saving:")
        
        try: 
            self.file = open(self.saveto, 'w')
        except Exception as err:
            print(f"Unexpected {err=}, {type(err)=}")
            raise
            
        try:
            self.filelist = os.listdir(self.folder)
        except Exception as err:
            print(f"Unexpected {err=}, {type(err)=}")
            raise
            
        total = len(self.filelist)
        print(f"Processing {str(total)} images...\n")
        
        # canvas for image
        self.canvas= Canvas(main, width=475, height= 475, background='gray90')
        self.canvas.grid(row=0, column=0)
        
        main.bind("<Key>", self.handle_keypress)
        
        image_path = os.path.join(self.folder, self.filelist[0])
        self.prep(image_path)
        self.currentfile = self.filelist[0]
        
        # set first image on canvas
        self.image_on_canvas = self.canvas.create_image(0, 0, anchor='nw', image=self.imgobj)
        
    def prep(self, my_path):
        
        try:
            img1 = io.imread(my_path)
        except OSError as err:
            print("OS error:", err)
        except ValueError as err:
            print("Got a value error 4.", err)
        except Exception as err:
            print(f"Unexpected {err=}, {type(err)=}")
            raise
            
        a = np.copy(img1[:, :, self.color])
        
        single_channel = ((a - a.min()) * (1/(a.max() - a.min()) * 255)).astype('uint8')

        new_image = Image.fromarray(single_channel)
        self.imgobj = ImageTk.PhotoImage(new_image)
        

    def show(self):
        self.canvas.itemconfig(self.image_on_canvas,image=self.imgobj)
        
    def handle_keypress(self, event):
        # write to the file and load the next image
        keyword = event.char
        
        print(f"{self.currentfile}: {keyword}")
        
        try:
            # Write image name and keyword to a file
            self.file.write(f"{self.currentfile}: {keyword}\n")
            self.file.flush()
        except OSError as err:
            print("OS error:", err)
        except ValueError as err:
            print("Got a value error 4.", err)
        except Exception as err:
            print(f"Unexpected {err=}, {type(err)=}")
            raise
        
        self.currentfile = None
        
        while self.currentfile == None:
            if not self.filelist:
                # exit gracefully
                exit_gracefully()
            elif self.filelist[0].endswith(('.jpg', '.jpeg', '.png', '.gif', '.tif')):
                self.currentfile = self.filelist.pop(0)
            else:
                self.filelist.pop(0)
            
        image_path = os.path.join(self.folder, self.currentfile)
        print("next up is", self.currentfile)
        
        self.prep(image_path)
        self.show()
        
#
#
#
def exit_gracefully():
    print("Processing complete, exiting")
    sys.exit()

#
# Main loop.  
# Iterate through files in indir, processing each one 
#
    
window = Tk()
window.geometry("500x500")
window.title("Classify Images")

test = ClassifyPopper(window)

window.mainloop()

window.destroy()
    
print("All images processed. Check 'image_keywords.txt' for results.")



