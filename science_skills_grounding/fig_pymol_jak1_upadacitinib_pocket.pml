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
set stick_radius, 0.17
set dash_radius, 0.08
set dash_gap, 0.35
set dash_color, marine
set label_font_id, 7
set label_size, 11
set label_color, black
set label_outline_color, white
set label_bg_color, white
set label_bg_transparency, 0.15

load ./artifacts/science_skills/structures/pdb/4IVB.pdb, jak1_4ivb
remove solvent
remove not (alt ''+A)
remove jak1_4ivb and chain B

hide everything, all
show cartoon, jak1_4ivb and polymer.protein
color gray85, jak1_4ivb and polymer.protein
set cartoon_transparency, 0.68, jak1_4ivb and polymer.protein

select p_loop, jak1_4ivb and chain A and resi 881-889
select hinge, jak1_4ivb and chain A and resi 956-960
select dfg_motif, jak1_4ivb and chain A and resi 1021-1023
color slate, p_loop
color forest, hinge
color crimson, dfg_motif
set cartoon_transparency, 0.25, hinge or dfg_motif or p_loop

select upa_core, jak1_4ivb and chain A and resn 1J5
select key_pocket, jak1_4ivb and chain A and resi 883+889+906+908+956+957+959+966+1007+1008+1021+1022
show sticks, key_pocket
color palecyan, key_pocket and elem C
color forest, (key_pocket and resi 956+957+959) and elem C
color crimson, (key_pocket and resi 1021+1022) and elem C
util.cnc key_pocket

show sticks, upa_core
set stick_radius, 0.24, upa_core
color brightorange, upa_core and elem C
util.cnc upa_core

distance hb_glu957, upa_core and name N16, jak1_4ivb and chain A and resi 957 and name O
distance hb_leu959, upa_core and name N11, jak1_4ivb and chain A and resi 959 and name N
distance hb_glu966, upa_core and name O4, jak1_4ivb and chain A and resi 966 and name OE1
set label_size, 10, hb_*
set label_color, marine, hb_*

orient upa_core | key_pocket
turn y, -35
turn x, 18
zoom upa_core | key_pocket, 7

label jak1_4ivb and chain A and resi 956 and name CE, "Met956 (GK)"
set label_position, [-2.5, -1.5, 1.5], jak1_4ivb and chain A and resi 956 and name CE
label jak1_4ivb and chain A and resi 957 and name CB, "Glu957 (hinge)"
set label_position, [-3.5, 0.0, 1.0], jak1_4ivb and chain A and resi 957 and name CB
label jak1_4ivb and chain A and resi 959 and name CD2, "Leu959 (hinge)"
set label_position, [-2.5, 2.5, 1.5], jak1_4ivb and chain A and resi 959 and name CD2
label jak1_4ivb and chain A and resi 966 and name OE2, "Glu966"
set label_position, [2.5, 2.0, 1.5], jak1_4ivb and chain A and resi 966 and name OE2
label jak1_4ivb and chain A and resi 908 and name NZ, "Lys908"
set label_position, [2.5, 2.5, 1.5], jak1_4ivb and chain A and resi 908 and name NZ
label jak1_4ivb and chain A and resi 1021 and name OD2, "Asp1021 (DFG)"
set label_position, [1.5, -2.5, 1.5], jak1_4ivb and chain A and resi 1021 and name OD2
label jak1_4ivb and chain A and resi 1022 and name CZ, "Phe1022"
set label_position, [-3.0, -2.5, 1.0], jak1_4ivb and chain A and resi 1022 and name CZ
label jak1_4ivb and chain A and resi 883 and name OE2, "Glu883 (P-loop)"
set label_position, [3.0, -1.0, 1.5], jak1_4ivb and chain A and resi 883 and name OE2
label upa_core and name C18, "1J5 (Upadacitinib core)"
set label_position, [2.5, -0.5, 2.5], upa_core and name C18

save ./artifacts/science_skills/structures/fig_pymol_jak1_upadacitinib_pocket.pse
png ./artifacts/science_skills/fig_pymol_jak1_upadacitinib_pocket.png, width=2400, height=1800, dpi=300, ray=1
quit
