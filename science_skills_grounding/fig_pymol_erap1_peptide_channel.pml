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
set dash_gap, 0.30
set dash_color, forest
set label_font_id, 7
set label_size, 11
set label_color, black
set label_outline_color, white
set label_bg_color, white
set label_bg_transparency, 0.15

load ./artifacts/science_skills/structures/pdb/6RQX.pdb, erap1_6rqx
remove solvent
remove not (alt ''+A)
remove erap1_6rqx and (chain C or chain D or chain E or resn SCN or resn EDO or resn PGE or resn NA or resn NAG)

hide everything, all
show cartoon, erap1_6rqx and chain A and polymer.protein

select dom1, erap1_6rqx and chain A and resi 46-254
select dom2, erap1_6rqx and chain A and resi 255-529
select dom3, erap1_6rqx and chain A and resi 530-614
select dom4, erap1_6rqx and chain A and resi 615-938

color palecyan, dom1
color slate, dom2
color wheat, dom3
color salmon, dom4
set cartoon_transparency, 0.78, dom1 or dom3 or dom4
set cartoon_transparency, 0.65, dom2

select cat_zn, erap1_6rqx and chain A and resn ZN
show spheres, cat_zn
set sphere_scale, 0.65, cat_zn
color magenta, cat_zn

select gamen_motif, erap1_6rqx and chain A and resi 317-321
select zn_triad, erap1_6rqx and chain A and resi 353+354+357+376+438
select channel_anchor, erap1_6rqx and chain A and resi 183+725+803+831
show sticks, gamen_motif or zn_triad or channel_anchor
color aquamarine, gamen_motif and elem C
color gold, zn_triad and elem C
color lightorange, channel_anchor and elem C
util.cnc gamen_motif or zn_triad or channel_anchor

select pep_10mer, erap1_6rqx and chain B
show sticks, pep_10mer
set stick_radius, 0.24, pep_10mer
color tv_green, pep_10mer and elem C
util.cnc pep_10mer

distance zn_h353, cat_zn, erap1_6rqx and chain A and resi 353 and name NE2
distance zn_h357, cat_zn, erap1_6rqx and chain A and resi 357 and name NE2
distance zn_e376, cat_zn, erap1_6rqx and chain A and resi 376 and name OE1
distance zn_kf2, cat_zn, erap1_6rqx and chain B and resi 1 and name O13
set label_size, 9.5, zn_h353
set label_size, 9.5, zn_h357
set label_size, 9.5, zn_e376
set label_size, 9.5, zn_kf2
set label_color, forest, zn_h353
set label_color, forest, zn_h357
set label_color, forest, zn_e376
set label_color, forest, zn_kf2

orient pep_10mer | gamen_motif | zn_triad | channel_anchor
turn x, 12
zoom pep_10mer | gamen_motif | zn_triad | channel_anchor, 9

label cat_zn, "Zn2+"
set label_position, [-3.6, 0.5, 3.0], cat_zn
label erap1_6rqx and chain A and resi 319 and name SD, "GAMEN (317-321)"
set label_position, [2.0, -3.5, 2.0], erap1_6rqx and chain A and resi 319 and name SD
label erap1_6rqx and chain A and resi 353 and name CB, "His353"
set label_position, [-3.0, 2.5, 1.5], erap1_6rqx and chain A and resi 353 and name CB
label erap1_6rqx and chain A and resi 357 and name CB, "His357"
set label_position, [2.5, 3.0, 1.5], erap1_6rqx and chain A and resi 357 and name CB
label erap1_6rqx and chain A and resi 376 and name CD, "Glu376"
set label_position, [3.5, 0.0, 1.5], erap1_6rqx and chain A and resi 376 and name CD
label erap1_6rqx and chain A and resi 438 and name CZ, "Tyr438"
set label_position, [-2.5, -3.5, 1.5], erap1_6rqx and chain A and resi 438 and name CZ
label erap1_6rqx and chain A and resi 725 and name CZ, "Arg725 (C-pocket)"
set label_position, [0.0, 3.0, 1.5], erap1_6rqx and chain A and resi 725 and name CZ
label erap1_6rqx and chain A and resi 831 and name CD, "Glu831"
set label_position, [0.0, -2.5, 1.5], erap1_6rqx and chain A and resi 831 and name CD
label erap1_6rqx and chain B and resi 6 and name CZ, "10-mer Phosphinic Peptide (Chain B)"
set label_position, [-2.0, 3.5, 2.0], erap1_6rqx and chain B and resi 6 and name CZ

save ./artifacts/science_skills/structures/fig_pymol_erap1_peptide_channel.pse
png ./artifacts/science_skills/fig_pymol_erap1_peptide_channel.png, width=2400, height=1800, dpi=300, ray=1
quit
