import cv2
import numpy as np

def analyze_board_structure(image_path):
    # 1. Load Image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load {image_path}")
        return

    # 2. ROI Selection (Top 75% roughly, opposite of your inventory script)
    h, w, _ = img.shape
    roi_h = int(h * 0.75)
    roi = img[0:roi_h, :]
    debug_img = roi.copy()

    # 3. Preprocessing for Grid Detection
    # Convert to grayscale
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    
    # REPLACEMENT: "Negative" of Overly White Space
    # Instead of looking for grid lines (edges), we look for the cells themselves 
    # by masking out the white background.
    # We assume the background is very bright (e.g., > 225).
    # THRESH_BINARY_INV: Turns bright pixels (background) to Black (0), 
    # and darker pixels (cells/colors) to White (255).
    _, thresh = cv2.threshold(gray, 225, 255, cv2.THRESH_BINARY_INV)

    # Morphological Cleanup
    # Use 'Open' (Erode -> Dilate) to remove small noise dots.
    # Use 'Close' (Dilate -> Erode) to ensure solid cell shapes.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    processed = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel, iterations=1)

    # 4. Find Contours
    contours, _ = cv2.findContours(processed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    cells = []
    
    print("Scanning for grid cells...")
    
    # 5. Filter for Square Grid Cells
    for cnt in contours:
        area = cv2.contourArea(cnt)
        
        # Filter: Too small = noise/text, Too large = whole board border
        if area < 1000 or area > 20000: 
            continue
            
        # Get Bounding Box
        x, y, cw, ch = cv2.boundingRect(cnt)
        aspect_ratio = float(cw)/ch
        
        # Filter: Must be roughly square (0.8 - 1.2 aspect ratio)
        if 0.8 <= aspect_ratio <= 1.2:
            
            # Further check: Approximating polygon to see if it's rectangular
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            
            if len(approx) == 4:
                # Sample the color from the center of this cell
                center_x, center_y = x + cw//2, y + ch//2
                
                # Verify we aren't sampling a white background (empty space)
                # You might need to adjust this threshold based on the specific "white" value
                b, g, r = roi[center_y, center_x]
                if b > 240 and g > 240 and r > 240:
                    continue # Skip empty white space

                cells.append({
                    'x': x, 'y': y, 'w': cw, 'h': ch,
                    'center': (center_x, center_y),
                    'color_bgr': (int(b), int(g), int(r))
                })

    if not cells:
        print("No grid cells found. Adjust Threshold/Area parameters.")
        # Fallback debug to see what went wrong
        cv2.imshow("Processed (Debug)", processed)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    # 6. Normalize to Grid Coordinates (Row, Col)
    # We assume the cells are roughly aligned. We need to snap them to a virtual grid.
    
    # Sort by Y (rows) then X (cols) to help logic, though we will calculate explicitly
    cells.sort(key=lambda k: (k['y'], k['x']))
    
    # Estimate cell size (median of found widths)
    avg_size = np.median([c['w'] for c in cells])
    
    # Find the "origin" (top-left most cell)
    min_x = min(c['x'] for c in cells)
    min_y = min(c['y'] for c in cells)
    
    grid_data = {} # Key: (row, col), Value: Cell Data
    
    for c in cells:
        # Calculate Row/Col index based on distance from origin / average size
        # We add 0.5 for rounding stability
        col_idx = int((c['x'] - min_x + (avg_size/2)) // avg_size)
        row_idx = int((c['y'] - min_y + (avg_size/2)) // avg_size)
        
        c['grid_pos'] = (row_idx, col_idx)
        grid_data[(row_idx, col_idx)] = c
        
        # Visualization: Draw the detected cell and its coordinate
        cv2.rectangle(debug_img, (c['x'], c['y']), (c['x']+c['w'], c['y']+c['h']), (0, 255, 0), 2)
        cv2.putText(debug_img, f"{row_idx},{col_idx}", (c['x']+5, c['y']+20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        # Visualization: Draw a circle of the detected color
        cv2.circle(debug_img, c['center'], 5, c['color_bgr'], -1)

    # 7. Zone/Section Building (Connected Components by Color)
    # We group connected cells that share a similar color into "Sections"
    sections = [] # List of lists of (row, col)
    visited = set()
    
    def get_color_distance(c1, c2):
        return np.linalg.norm(np.array(c1) - np.array(c2))

    # Iterate through all detected cells to group them
    for pos, cell_data in grid_data.items():
        if pos in visited:
            continue
            
        # Start a new section
        current_section = []
        queue = [pos]
        visited.add(pos)
        
        # Reference color for this section (using the first cell's color)
        ref_color = cell_data['color_bgr']
        
        while queue:
            curr_pos = queue.pop(0)
            current_section.append(curr_pos)
            
            r, c = curr_pos
            # Check 4 neighbors (Up, Down, Left, Right)
            neighbors = [(r+1, c), (r-1, c), (r, c+1), (r, c-1)]
            
            for nr, nc in neighbors:
                if (nr, nc) in grid_data and (nr, nc) not in visited:
                    neighbor_color = grid_data[(nr, nc)]['color_bgr']
                    
                    # Color similarity check (Threshold ~40 is usually good for BGR)
                    if get_color_distance(ref_color, neighbor_color) < 40:
                        visited.add((nr, nc))
                        queue.append((nr, nc))
        
        sections.append(current_section)

    print(f"Found {len(sections)} distinct colored sections.")
    
    # Visualization: Draw section IDs
    for i, section in enumerate(sections):
        # Generate a unique color for visualization of this section ID
        np.random.seed(i) 
        vis_color = np.random.randint(0, 255, 3).tolist()
        
        for (r, c) in section:
            cell = grid_data[(r, c)]
            # Draw a thick border in the unique section color
            cv2.rectangle(debug_img, (cell['x'], cell['y']), 
                         (cell['x']+cell['w'], cell['y']+cell['h']), vis_color, 3)
            # Label the section ID
            cv2.putText(debug_img, f"S{i}", (cell['x']+5, cell['y']+cell['h']-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    print(f"Detected {len(cells)} valid grid cells.")
    print(f"Grid Dimensions estimated based on max Row/Col: {max(c['grid_pos'][0] for c in cells)+1}x{max(c['grid_pos'][1] for c in cells)+1}")

    # Show results
    cv2.imshow("Board Reconstruction", debug_img)
    cv2.imshow("Processed (Threshold+Morph)", processed)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    filename = input("Enter the screenshot filename (e.g., hardtest.png): ")
    analyze_board_structure(filename)