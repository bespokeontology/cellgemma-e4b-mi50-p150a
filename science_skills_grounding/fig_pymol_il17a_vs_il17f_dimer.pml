reinitialize
bg_color white
set ray_opaque_background, 1
set ray_shadows, 0
set ambient, 0.35
set direct, 0.65
set specular, 0.12
set cartoon_fancy_helices, 1
set cartoon_smooth_loops, 1
set cartoon_flat_sheets, 1
set stick_radius, 0.20
set label_font_id, 7
set label_size, 10
set label_color, black
set label_outline_color, white
set label_bg_color, white
set label_bg_transparency, 0.85

load ./artifacts/science_skills/structures/pdb/8DYG.pdb, il17a_homodimer
load ./artifacts/science_skills/structures/pdb/6HGO.pdb, il17f_homodimer
load ./artifacts/science_skills/structures/pdb/8DYG.pdb, il17a_overlay
load ./artifacts/science_skills/structures/pdb/6HGO.pdb, il17f_overlay
load ./artifacts/science_skills/structures/pdb/5N92.pdb, il17af_heterodimer

remove solvent
remove not (alt ''+A)
remove il17f_homodimer and not (chain A or chain B)
remove il17f_homodimer and hetatm
remove il17f_overlay and not (chain A or chain B)
remove il17f_overlay and hetatm
remove il17af_heterodimer and hetatm

align il17f_homodimer and polymer.protein, il17a_homodimer and polymer.protein
align il17f_overlay and polymer.protein, il17a_overlay and polymer.protein
align il17af_heterodimer and polymer.protein, il17a_homodimer and polymer.protein

orient il17a_homodimer
pseudoatom title_p1, il17a_homodimer
pseudoatom title_p2, il17a_homodimer
pseudoatom title_p3, il17a_homodimer
pseudoatom title_p4, il17a_homodimer

translate [-50, 24, 0], il17a_homodimer, camera=1
translate [-50, 44, 0], title_p1, camera=1
translate [50, 24, 0], il17f_homodimer, camera=1
translate [50, 44, 0], title_p2, camera=1
translate [-50, -26, 0], il17a_overlay, camera=1
translate [-50, -26, 0], il17f_overlay, camera=1
translate [-50, -4, 0], title_p3, camera=1
translate [50, -26, 0], il17af_heterodimer, camera=1
translate [50, -4, 0], title_p4, camera=1

hide everything, all
show cartoon, polymer.protein

# Panel 1 (Top-Left): IL-17A Homodimer (8DYG, 1.49 A)
color deepteal, il17a_homodimer and chain A
color cyan, il17a_homodimer and chain B
show sticks, il17a_homodimer and resn U5Q
color brightorange, il17a_homodimer and resn U5Q and elem C
util.cnc il17a_homodimer and resn U5Q
show sticks, il17a_homodimer and resn CYS
color yellow, il17a_homodimer and resn CYS and elem C
show sticks, il17a_homodimer and ((chain A and resi 69+100+101+103) or (chain B and resi 110))
set stick_radius, 0.14, il17a_homodimer and polymer.protein

# Panel 2 (Top-Right): IL-17F Homodimer (6HGO, 2.10 A)
color salmon, il17f_homodimer and chain A
color lightorange, il17f_homodimer and chain B
show sticks, il17f_homodimer and resn CYS
color yellow, il17f_homodimer and resn CYS and elem C

# Panel 3 (Bottom-Left): 3D Superposition (RMSD 1.35 A)
color teal, il17a_overlay and polymer.protein
color salmon, il17f_overlay and polymer.protein
set cartoon_transparency, 0.25, il17f_overlay
show sticks, il17a_overlay and resn U5Q
color brightorange, il17a_overlay and resn U5Q and elem C

# Panel 4 (Bottom-Right): IL-17A/F Heterodimer (5N92, 2.30 A)
color deepteal, il17af_heterodimer and chain A
color salmon, il17af_heterodimer and chain F
show sticks, il17af_heterodimer and resn CYS
color yellow, il17af_heterodimer and resn CYS and elem C

set label_size, 10.5, title_*
label title_p1, "IL-17A Homodimer (8DYG, 1.49 A)"
label title_p2, "IL-17F Homodimer (6HGO, 2.10 A)"
label title_p3, "3D Overlay (RMSD = 1.35 A, 176 res)"
label title_p4, "IL-17A/F Heterodimer (5N92, 2.30 A)"

label il17a_homodimer and chain A and resn U5Q and name C12, "U5Q pocket"
set label_position, [-15, 2, 2], il17a_homodimer and chain A and resn U5Q and name C12
label il17a_homodimer and chain B and resi 110 and name CA, "Met110(B)"
set label_position, [-14, -9, 2], il17a_homodimer and chain B and resi 110 and name CA
label il17f_homodimer and chain B and resi 102 and name CA, "Cys102 knot"
set label_position, [-2, -14, 2], il17f_homodimer and chain B and resi 102 and name CA
label il17af_heterodimer and chain A and resi 80 and name CA, "Chain A (IL-17A)"
set label_position, [-26, 0, 2], il17af_heterodimer and chain A and resi 80 and name CA
label il17af_heterodimer and chain F and resi 110 and name CA, "Chain F (IL-17F)"
set label_position, [2, -25, 2], il17af_heterodimer and chain F and resi 110 and name CA

center all
zoom all, 2
save ./artifacts/science_skills/structures/fig_pymol_il17a_vs_il17f_dimer.pse
png ./artifacts/science_skills/fig_pymol_il17a_vs_il17f_dimer.png, width=2400, height=1800, dpi=300, ray=1
quit
