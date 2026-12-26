// The inner loops of glimmer.cu's products with four tiles of tokens a wave: GLIMMER_LOOP_1 for one panel of 16 matrix rows
// a wave, GLIMMER_LOOP_2 for two, and the registers they expect their operands in.
// Written by tools/glimmer_loops.py, which explains them and tests them on made-up numbers. Do not edit.

#define GLIMMER_LOOP_1_SUMS(F) "=&{v[1:8]}"(F[0]), "=&{v[9:16]}"(F[1]), "=&{v[17:24]}"(F[2]), "=&{v[25:32]}"(F[3])
#define GLIMMER_LOOP_1_LANES(A) "{v149}"((A).lane16), "{v152}"((A).thread16), "{v153}"((A).token16), "{v156}"((A).lane4)
#define GLIMMER_LOOP_1_CLOBBERS \
    "v0", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", \
    "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55", "v56", "v57", "v58", "v59", "v60", "v61", "v62", "v63", \
    "v64", "v65", "v66", "v67", "v68", "v69", "v70", "v71", "v72", "v73", "v74", "v75", "v76", "v77", "v78", "v79", \
    "v80", "v81", "v82", "v83", "v84", "v85", "v86", "v87", "v88", "v89", "v90", "v91", "v92", "v93", "v94", "v95", \
    "v96", "v97", "v98", "v99", "v100", "v101", "v102", "v103", "v104", "v105", "v106", "v107", "v108", "v109", "v110", "v111", \
    "v112", "v113", "v114", "v115", "v116", "v117", "v118", "v119", "v120", "v121", "v122", "v123", "v124", "v125", "v126", "v127", \
    "v128", "v129", "v130", "v131", "v132", "v133", "v134", "v135", "v136", "v137", "v138", "v139", "v140", "v141", "v142", "v143", \
    "v144", "v145", "v146", "v147", "v148", "v150", "v151", "v154", "v155", "v158", "v159"
#if __HIP_DEVICE_COMPILE__
#define GLIMMER_LOOP_1 \
    "global_load_b128 v[33:36], v152, %[x0] offset:0\n" \
    "global_load_b128 v[37:40], v152, %[x0] offset:4096\n" \
    "global_load_b128 v[41:44], v152, %[x0] offset:8192\n" \
    "global_load_b128 v[45:48], v152, %[x0] offset:12288\n" \
    "global_load_b128 v[81:84], v149, %[w0] offset:128\n" \
    "global_load_b128 v[85:88], v149, %[w0] offset:640\n" \
    "global_load_b128 v[89:92], v149, %[w0] offset:1152\n" \
    "global_load_b128 v[93:96], v149, %[w0] offset:1664\n" \
    "global_load_b32 v148, v156, %[w0] offset:0\n" \
    "global_load_b128 v[132:135], v153, %[s0] offset:0\n" \
    "v_dual_mov_b32 v0, 0 :: v_dual_mov_b32 v1, 0\n" \
    "v_dual_mov_b32 v2, 0 :: v_dual_mov_b32 v3, 0\n" \
    "v_dual_mov_b32 v4, 0 :: v_dual_mov_b32 v5, 0\n" \
    "v_dual_mov_b32 v6, 0 :: v_dual_mov_b32 v7, 0\n" \
    "v_dual_mov_b32 v8, 0 :: v_dual_mov_b32 v9, 0\n" \
    "v_dual_mov_b32 v10, 0 :: v_dual_mov_b32 v11, 0\n" \
    "v_dual_mov_b32 v12, 0 :: v_dual_mov_b32 v13, 0\n" \
    "v_dual_mov_b32 v14, 0 :: v_dual_mov_b32 v15, 0\n" \
    "v_dual_mov_b32 v16, 0 :: v_dual_mov_b32 v17, 0\n" \
    "v_dual_mov_b32 v18, 0 :: v_dual_mov_b32 v19, 0\n" \
    "v_dual_mov_b32 v20, 0 :: v_dual_mov_b32 v21, 0\n" \
    "v_dual_mov_b32 v22, 0 :: v_dual_mov_b32 v23, 0\n" \
    "v_dual_mov_b32 v24, 0 :: v_dual_mov_b32 v25, 0\n" \
    "v_dual_mov_b32 v26, 0 :: v_dual_mov_b32 v27, 0\n" \
    "v_dual_mov_b32 v28, 0 :: v_dual_mov_b32 v29, 0\n" \
    "v_dual_mov_b32 v30, 0 :: v_dual_mov_b32 v31, 0\n" \
    "v_dual_mov_b32 v32, 0 :: v_dual_mov_b32 v113, 0\n" \
    "v_dual_mov_b32 v114, 0 :: v_dual_mov_b32 v115, 0\n" \
    "v_dual_mov_b32 v124, 0 :: v_dual_mov_b32 v125, 0\n" \
    "v_dual_mov_b32 v126, 0 :: v_dual_mov_b32 v127, 0\n" \
    "v_dual_mov_b32 v128, 0 :: v_dual_mov_b32 v129, 0\n" \
    "v_dual_mov_b32 v130, 0 :: v_dual_mov_b32 v131, 0\n" \
    "v_dual_mov_b32 v136, 0 :: v_dual_mov_b32 v137, 0\n" \
    "v_dual_mov_b32 v138, 0 :: v_dual_mov_b32 v139, 0\n" \
    "v_dual_mov_b32 v140, 0 :: v_dual_mov_b32 v141, 0\n" \
    "v_dual_mov_b32 v142, 0 :: v_dual_mov_b32 v143, 0\n" \
    "v_dual_mov_b32 v146, 0 :: v_dual_mov_b32 v147, 0\n" \
    "v_dual_mov_b32 v150, 0 :: v_dual_mov_b32 v151, 0\n" \
    "v_dual_mov_b32 v154, 0 :: v_dual_mov_b32 v155, 0\n" \
    "v_dual_mov_b32 v158, 0 :: v_dual_mov_b32 v159, 0\n" \
    "s_wait_loadcnt 0x9\n" \
    "ds_store_b128 v152, v[33:36] offset:0\n" \
    "s_wait_loadcnt 0x8\n" \
    "ds_store_b128 v152, v[37:40] offset:4096\n" \
    "s_wait_loadcnt 0x7\n" \
    "ds_store_b128 v152, v[41:44] offset:8192\n" \
    "s_wait_loadcnt 0x6\n" \
    "ds_store_b128 v152, v[45:48] offset:12288\n" \
    "global_load_b128 v[33:36], v152, %[x1] offset:0\n" \
    "global_load_b128 v[37:40], v152, %[x1] offset:4096\n" \
    "global_load_b128 v[41:44], v152, %[x1] offset:8192\n" \
    "global_load_b128 v[45:48], v152, %[x1] offset:12288\n" \
    "global_load_b128 v[97:100], v149, %[w0] offset:2176\n" \
    "global_load_b128 v[101:104], v149, %[w0] offset:2688\n" \
    "global_load_b128 v[105:108], v149, %[w0] offset:3200\n" \
    "global_load_b128 v[109:112], v149, %[w0] offset:3712\n" \
    "s_add_nc_u64 %[x0], %[x0], %[xstep]\n" \
    "s_add_nc_u64 %[w0], %[w0], 4224\n" \
    "s_wait_alu depctr_sa_sdst(0)\n" \
    "s_wait_dscnt 0x0\n" \
    "s_barrier_signal -1\n" \
    "s_barrier_wait -1\n" \
    "s_barrier_signal -1\n" \
    "ds_load_b128 v[49:52], v149 offset:0\n" \
    "ds_load_b128 v[53:56], v149 offset:512\n" \
    "ds_load_b128 v[57:60], v149 offset:1024\n" \
    "ds_load_b128 v[61:64], v149 offset:1536\n" \
    "ds_load_b128 v[65:68], v149 offset:2048\n" \
    "ds_load_b128 v[69:72], v149 offset:2560\n" \
    "ds_load_b128 v[73:76], v149 offset:3072\n" \
    "ds_load_b128 v[77:80], v149 offset:3584\n" \
    ".p2align 6\n" \
    ".Lglp_next_%=:\n" \
    "s_wait_loadcnt 0x9\n" \
    "v_fma_mix_f32 v144, v148, 1.0, 0 op_sel_hi:[1,0,0]\n" \
    "v_fma_mix_f32 v145, v148, 1.0, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]\n" \
    "s_cmp_eq_u32 %[n], 1\n" \
    "s_cbranch_scc1 .Lglp_1_%=\n" \
    "global_load_b32 v148, v156, %[w0] offset:0\n" \
    ".Lglp_1_%=:\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[81:82], v[49:50], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[83:84], v[51:52], v[116:123] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[85:86], v[53:54], v[116:123] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[87:88], v[55:56], v[116:123] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[89:90], v[57:58], v[116:123] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[91:92], v[59:60], v[116:123] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[93:94], v[61:62], v[116:123] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[95:96], v[63:64], v[116:123] neg_lo:[0,1,0]\n" \
    "ds_load_b128 v[49:52], v149 offset:4096\n" \
    "ds_load_b128 v[53:56], v149 offset:4608\n" \
    "ds_load_b128 v[57:60], v149 offset:5120\n" \
    "ds_load_b128 v[61:64], v149 offset:5632\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v124, v114, v137 :: v_dual_lshlrev_b32 v119, 4, v119\n" \
    "v_dual_fmac_f32 v125, v115, v136 :: v_dual_lshlrev_b32 v118, 4, v118\n" \
    "v_dual_fmac_f32 v126, v143, v136 :: v_dual_lshlrev_b32 v117, 4, v117\n" \
    "v_dual_fmac_f32 v127, v142, v137 :: v_dual_lshlrev_b32 v116, 4, v116\n" \
    "v_dual_fmac_f32 v128, v146, v137 :: v_dual_lshlrev_b32 v123, 4, v123\n" \
    "v_dual_fmac_f32 v129, v147, v136 :: v_dual_lshlrev_b32 v122, 4, v122\n" \
    "v_dual_fmac_f32 v130, v151, v136 :: v_dual_lshlrev_b32 v121, 4, v121\n" \
    "v_dual_fmac_f32 v131, v150, v137 :: v_dual_lshlrev_b32 v120, 4, v120\n" \
    "global_load_b128 v[136:139], v153, %[s0] offset:256\n" \
    "v_permlane16_b32 v114, v145, 0, 0\n" \
    "v_permlane16_b32 v115, v145, 0x11111111, 0x11111111\n" \
    "v_permlane16_b32 v143, v145, 0x22222222, 0x22222222\n" \
    "v_permlane16_b32 v142, v145, 0x33333333, 0x33333333\n" \
    "v_permlane16_b32 v146, v145, 0x44444444, 0x44444444\n" \
    "v_permlane16_b32 v147, v145, 0x55555555, 0x55555555\n" \
    "v_permlane16_b32 v151, v145, 0x66666666, 0x66666666\n" \
    "v_permlane16_b32 v150, v145, 0x77777777, 0x77777777\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[81:82], v[65:66], v[116:123] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[83:84], v[67:68], v[116:123] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[85:86], v[69:70], v[116:123] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[87:88], v[71:72], v[116:123] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[89:90], v[73:74], v[116:123] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[91:92], v[75:76], v[116:123] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[93:94], v[77:78], v[116:123] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[95:96], v[79:80], v[116:123] neg_lo:[0,0,0]\n" \
    "ds_load_b128 v[65:68], v149 offset:6144\n" \
    "ds_load_b128 v[69:72], v149 offset:6656\n" \
    "ds_load_b128 v[73:76], v149 offset:7168\n" \
    "ds_load_b128 v[77:80], v149 offset:7680\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v25, v155, v124 :: v_dual_sub_f32 v118, %[c0], v118\n" \
    "v_dual_fmac_f32 v26, v0, v125 :: v_dual_sub_f32 v119, %[c0], v119\n" \
    "v_dual_fmac_f32 v27, v113, v126 :: v_dual_sub_f32 v116, %[c0], v116\n" \
    "v_dual_fmac_f32 v28, v154, v127 :: v_dual_sub_f32 v117, %[c0], v117\n" \
    "v_dual_fmac_f32 v29, v159, v128 :: v_dual_sub_f32 v122, %[c0], v122\n" \
    "v_dual_fmac_f32 v30, v140, v129 :: v_dual_sub_f32 v123, %[c0], v123\n" \
    "v_dual_fmac_f32 v31, v141, v130 :: v_dual_sub_f32 v120, %[c0], v120\n" \
    "v_dual_fmac_f32 v32, v158, v131 :: v_dual_sub_f32 v121, %[c0], v121\n" \
    "v_permlane16_b32 v155, v144, 0, 0\n" \
    "v_permlane16_b32 v0, v144, 0x11111111, 0x11111111\n" \
    "v_permlane16_b32 v113, v144, 0x22222222, 0x22222222\n" \
    "v_permlane16_b32 v154, v144, 0x33333333, 0x33333333\n" \
    "v_permlane16_b32 v159, v144, 0x44444444, 0x44444444\n" \
    "v_permlane16_b32 v140, v144, 0x55555555, 0x55555555\n" \
    "v_permlane16_b32 v141, v144, 0x66666666, 0x66666666\n" \
    "v_permlane16_b32 v158, v144, 0x77777777, 0x77777777\n" \
    "s_wait_loadcnt 0x5\n" \
    "v_dual_mul_f32 v116, v116, v134 :: v_dual_mul_f32 v119, v134, v119\n" \
    "v_dual_mul_f32 v118, v118, v135 :: v_dual_mul_f32 v117, v135, v117\n" \
    "v_dual_mul_f32 v120, v120, v134 :: v_dual_mul_f32 v123, v134, v123\n" \
    "v_dual_mul_f32 v122, v122, v135 :: v_dual_mul_f32 v121, v135, v121\n" \
    "s_barrier_wait -1\n" \
    "ds_store_b128 v152, v[33:36] offset:16384\n" \
    "ds_store_b128 v152, v[37:40] offset:20480\n" \
    "ds_store_b128 v152, v[41:44] offset:24576\n" \
    "ds_store_b128 v152, v[45:48] offset:28672\n" \
    "s_cmp_eq_u32 %[n], 1\n" \
    "s_cbranch_scc1 .Lglp_2_%=\n" \
    "global_load_b128 v[33:36], v152, %[x0] offset:0\n" \
    "global_load_b128 v[37:40], v152, %[x0] offset:4096\n" \
    "global_load_b128 v[41:44], v152, %[x0] offset:8192\n" \
    "global_load_b128 v[45:48], v152, %[x0] offset:12288\n" \
    ".Lglp_2_%=:\n" \
    "s_wait_dscnt 0xb\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[81:82], v[49:50], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[83:84], v[51:52], v[124:131] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0xa\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[85:86], v[53:54], v[124:131] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[87:88], v[55:56], v[124:131] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x9\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[89:90], v[57:58], v[124:131] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[91:92], v[59:60], v[124:131] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x8\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[93:94], v[61:62], v[124:131] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[95:96], v[63:64], v[124:131] neg_lo:[0,1,0]\n" \
    "ds_load_b128 v[49:52], v149 offset:8192\n" \
    "ds_load_b128 v[53:56], v149 offset:8704\n" \
    "ds_load_b128 v[57:60], v149 offset:9216\n" \
    "ds_load_b128 v[61:64], v149 offset:9728\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v116, v114, v133 :: v_dual_lshlrev_b32 v127, 4, v127\n" \
    "v_dual_fmac_f32 v117, v115, v132 :: v_dual_lshlrev_b32 v126, 4, v126\n" \
    "v_dual_fmac_f32 v118, v143, v132 :: v_dual_lshlrev_b32 v125, 4, v125\n" \
    "v_dual_fmac_f32 v119, v142, v133 :: v_dual_lshlrev_b32 v124, 4, v124\n" \
    "v_dual_fmac_f32 v120, v146, v133 :: v_dual_lshlrev_b32 v131, 4, v131\n" \
    "v_dual_fmac_f32 v121, v147, v132 :: v_dual_lshlrev_b32 v130, 4, v130\n" \
    "v_dual_fmac_f32 v122, v151, v132 :: v_dual_lshlrev_b32 v129, 4, v129\n" \
    "v_dual_fmac_f32 v123, v150, v133 :: v_dual_lshlrev_b32 v128, 4, v128\n" \
    "global_load_b128 v[132:135], v153, %[s0] offset:512\n" \
    "s_wait_dscnt 0xb\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[81:82], v[65:66], v[124:131] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[83:84], v[67:68], v[124:131] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0xa\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[85:86], v[69:70], v[124:131] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[87:88], v[71:72], v[124:131] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x9\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[89:90], v[73:74], v[124:131] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[91:92], v[75:76], v[124:131] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x8\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[93:94], v[77:78], v[124:131] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[95:96], v[79:80], v[124:131] neg_lo:[0,0,0]\n" \
    "ds_load_b128 v[65:68], v149 offset:10240\n" \
    "ds_load_b128 v[69:72], v149 offset:10752\n" \
    "ds_load_b128 v[73:76], v149 offset:11264\n" \
    "ds_load_b128 v[77:80], v149 offset:11776\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v1, v155, v116 :: v_dual_sub_f32 v126, %[c0], v126\n" \
    "v_dual_fmac_f32 v2, v0, v117 :: v_dual_sub_f32 v127, %[c0], v127\n" \
    "v_dual_fmac_f32 v3, v113, v118 :: v_dual_sub_f32 v124, %[c0], v124\n" \
    "v_dual_fmac_f32 v4, v154, v119 :: v_dual_sub_f32 v125, %[c0], v125\n" \
    "v_dual_fmac_f32 v5, v159, v120 :: v_dual_sub_f32 v130, %[c0], v130\n" \
    "v_dual_fmac_f32 v6, v140, v121 :: v_dual_sub_f32 v131, %[c0], v131\n" \
    "v_dual_fmac_f32 v7, v141, v122 :: v_dual_sub_f32 v128, %[c0], v128\n" \
    "v_dual_fmac_f32 v8, v158, v123 :: v_dual_sub_f32 v129, %[c0], v129\n" \
    "s_wait_loadcnt 0x1\n" \
    "v_dual_mul_f32 v124, v124, v138 :: v_dual_mul_f32 v127, v138, v127\n" \
    "v_dual_mul_f32 v126, v126, v139 :: v_dual_mul_f32 v125, v139, v125\n" \
    "v_dual_mul_f32 v128, v128, v138 :: v_dual_mul_f32 v131, v138, v131\n" \
    "v_dual_mul_f32 v130, v130, v139 :: v_dual_mul_f32 v129, v139, v129\n" \
    "s_wait_dscnt 0x8\n" \
    "s_barrier_signal -1\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[81:82], v[49:50], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[83:84], v[51:52], v[116:123] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[85:86], v[53:54], v[116:123] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[87:88], v[55:56], v[116:123] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[89:90], v[57:58], v[116:123] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[91:92], v[59:60], v[116:123] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[93:94], v[61:62], v[116:123] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[95:96], v[63:64], v[116:123] neg_lo:[0,1,0]\n" \
    "ds_load_b128 v[49:52], v149 offset:12288\n" \
    "ds_load_b128 v[53:56], v149 offset:12800\n" \
    "ds_load_b128 v[57:60], v149 offset:13312\n" \
    "ds_load_b128 v[61:64], v149 offset:13824\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v124, v114, v137 :: v_dual_lshlrev_b32 v119, 4, v119\n" \
    "v_dual_fmac_f32 v125, v115, v136 :: v_dual_lshlrev_b32 v118, 4, v118\n" \
    "v_dual_fmac_f32 v126, v143, v136 :: v_dual_lshlrev_b32 v117, 4, v117\n" \
    "v_dual_fmac_f32 v127, v142, v137 :: v_dual_lshlrev_b32 v116, 4, v116\n" \
    "v_dual_fmac_f32 v128, v146, v137 :: v_dual_lshlrev_b32 v123, 4, v123\n" \
    "v_dual_fmac_f32 v129, v147, v136 :: v_dual_lshlrev_b32 v122, 4, v122\n" \
    "v_dual_fmac_f32 v130, v151, v136 :: v_dual_lshlrev_b32 v121, 4, v121\n" \
    "v_dual_fmac_f32 v131, v150, v137 :: v_dual_lshlrev_b32 v120, 4, v120\n" \
    "global_load_b128 v[136:139], v153, %[s0] offset:768\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[81:82], v[65:66], v[116:123] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[83:84], v[67:68], v[116:123] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[85:86], v[69:70], v[116:123] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[87:88], v[71:72], v[116:123] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[89:90], v[73:74], v[116:123] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[91:92], v[75:76], v[116:123] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[93:94], v[77:78], v[116:123] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[95:96], v[79:80], v[116:123] neg_lo:[0,0,0]\n" \
    "ds_load_b128 v[65:68], v149 offset:14336\n" \
    "ds_load_b128 v[69:72], v149 offset:14848\n" \
    "ds_load_b128 v[73:76], v149 offset:15360\n" \
    "ds_load_b128 v[77:80], v149 offset:15872\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v9, v155, v124 :: v_dual_sub_f32 v118, %[c0], v118\n" \
    "v_dual_fmac_f32 v10, v0, v125 :: v_dual_sub_f32 v119, %[c0], v119\n" \
    "v_dual_fmac_f32 v11, v113, v126 :: v_dual_sub_f32 v116, %[c0], v116\n" \
    "v_dual_fmac_f32 v12, v154, v127 :: v_dual_sub_f32 v117, %[c0], v117\n" \
    "v_dual_fmac_f32 v13, v159, v128 :: v_dual_sub_f32 v122, %[c0], v122\n" \
    "v_dual_fmac_f32 v14, v140, v129 :: v_dual_sub_f32 v123, %[c0], v123\n" \
    "v_dual_fmac_f32 v15, v141, v130 :: v_dual_sub_f32 v120, %[c0], v120\n" \
    "v_dual_fmac_f32 v16, v158, v131 :: v_dual_sub_f32 v121, %[c0], v121\n" \
    "s_wait_loadcnt 0x1\n" \
    "v_dual_mul_f32 v116, v116, v134 :: v_dual_mul_f32 v119, v134, v119\n" \
    "v_dual_mul_f32 v118, v118, v135 :: v_dual_mul_f32 v117, v135, v117\n" \
    "v_dual_mul_f32 v120, v120, v134 :: v_dual_mul_f32 v123, v134, v123\n" \
    "v_dual_mul_f32 v122, v122, v135 :: v_dual_mul_f32 v121, v135, v121\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[81:82], v[49:50], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[83:84], v[51:52], v[124:131] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[85:86], v[53:54], v[124:131] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[87:88], v[55:56], v[124:131] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[89:90], v[57:58], v[124:131] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[91:92], v[59:60], v[124:131] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[93:94], v[61:62], v[124:131] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[95:96], v[63:64], v[124:131] neg_lo:[0,1,0]\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v116, v114, v133 :: v_dual_lshlrev_b32 v127, 4, v127\n" \
    "v_dual_fmac_f32 v117, v115, v132 :: v_dual_lshlrev_b32 v126, 4, v126\n" \
    "v_dual_fmac_f32 v118, v143, v132 :: v_dual_lshlrev_b32 v125, 4, v125\n" \
    "v_dual_fmac_f32 v119, v142, v133 :: v_dual_lshlrev_b32 v124, 4, v124\n" \
    "v_dual_fmac_f32 v120, v146, v133 :: v_dual_lshlrev_b32 v131, 4, v131\n" \
    "v_dual_fmac_f32 v121, v147, v132 :: v_dual_lshlrev_b32 v130, 4, v130\n" \
    "v_dual_fmac_f32 v122, v151, v132 :: v_dual_lshlrev_b32 v129, 4, v129\n" \
    "v_dual_fmac_f32 v123, v150, v133 :: v_dual_lshlrev_b32 v128, 4, v128\n" \
    "global_load_b128 v[132:135], v153, %[s1] offset:0\n" \
    "s_barrier_wait -1\n" \
    "s_cmp_eq_u32 %[n], 1\n" \
    "s_cbranch_scc1 .Lglp_3_%=\n" \
    "s_wait_dscnt 0x0\n" \
    "s_barrier_signal -1\n" \
    ".Lglp_3_%=:\n" \
    "ds_load_b128 v[49:52], v149 offset:16384\n" \
    "ds_load_b128 v[53:56], v149 offset:16896\n" \
    "ds_load_b128 v[57:60], v149 offset:17408\n" \
    "ds_load_b128 v[61:64], v149 offset:17920\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[81:82], v[65:66], v[124:131] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[83:84], v[67:68], v[124:131] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[85:86], v[69:70], v[124:131] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[87:88], v[71:72], v[124:131] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[89:90], v[73:74], v[124:131] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[91:92], v[75:76], v[124:131] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[93:94], v[77:78], v[124:131] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[95:96], v[79:80], v[124:131] neg_lo:[0,0,0]\n" \
    "s_cmp_eq_u32 %[n], 1\n" \
    "s_cbranch_scc1 .Lglp_4_%=\n" \
    "global_load_b128 v[81:84], v149, %[w0] offset:128\n" \
    "global_load_b128 v[85:88], v149, %[w0] offset:640\n" \
    "global_load_b128 v[89:92], v149, %[w0] offset:1152\n" \
    "global_load_b128 v[93:96], v149, %[w0] offset:1664\n" \
    ".Lglp_4_%=:\n" \
    "ds_load_b128 v[65:68], v149 offset:18432\n" \
    "ds_load_b128 v[69:72], v149 offset:18944\n" \
    "ds_load_b128 v[73:76], v149 offset:19456\n" \
    "ds_load_b128 v[77:80], v149 offset:19968\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v17, v155, v116 :: v_dual_sub_f32 v126, %[c0], v126\n" \
    "v_dual_fmac_f32 v18, v0, v117 :: v_dual_sub_f32 v127, %[c0], v127\n" \
    "v_dual_fmac_f32 v19, v113, v118 :: v_dual_sub_f32 v124, %[c0], v124\n" \
    "v_dual_fmac_f32 v20, v154, v119 :: v_dual_sub_f32 v125, %[c0], v125\n" \
    "v_dual_fmac_f32 v21, v159, v120 :: v_dual_sub_f32 v130, %[c0], v130\n" \
    "v_dual_fmac_f32 v22, v140, v121 :: v_dual_sub_f32 v131, %[c0], v131\n" \
    "v_dual_fmac_f32 v23, v141, v122 :: v_dual_sub_f32 v128, %[c0], v128\n" \
    "v_dual_fmac_f32 v24, v158, v123 :: v_dual_sub_f32 v129, %[c0], v129\n" \
    "s_wait_loadcnt 0x1\n" \
    "v_dual_mul_f32 v124, v124, v138 :: v_dual_mul_f32 v127, v138, v127\n" \
    "v_dual_mul_f32 v126, v126, v139 :: v_dual_mul_f32 v125, v139, v125\n" \
    "v_dual_mul_f32 v128, v128, v138 :: v_dual_mul_f32 v131, v138, v131\n" \
    "v_dual_mul_f32 v130, v130, v139 :: v_dual_mul_f32 v129, v139, v129\n" \
    "s_add_nc_u64 %[x1], %[x1], %[xstep]\n" \
    "s_add_nc_u64 %[s0], %[s0], %[sstep]\n" \
    "s_wait_alu depctr_sa_sdst(0)\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[97:98], v[49:50], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[99:100], v[51:52], v[116:123] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[101:102], v[53:54], v[116:123] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[103:104], v[55:56], v[116:123] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[105:106], v[57:58], v[116:123] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[107:108], v[59:60], v[116:123] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[109:110], v[61:62], v[116:123] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[111:112], v[63:64], v[116:123] neg_lo:[0,1,0]\n" \
    "ds_load_b128 v[49:52], v149 offset:20480\n" \
    "ds_load_b128 v[53:56], v149 offset:20992\n" \
    "ds_load_b128 v[57:60], v149 offset:21504\n" \
    "ds_load_b128 v[61:64], v149 offset:22016\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v124, v114, v137 :: v_dual_lshlrev_b32 v119, 4, v119\n" \
    "v_dual_fmac_f32 v125, v115, v136 :: v_dual_lshlrev_b32 v118, 4, v118\n" \
    "v_dual_fmac_f32 v126, v143, v136 :: v_dual_lshlrev_b32 v117, 4, v117\n" \
    "v_dual_fmac_f32 v127, v142, v137 :: v_dual_lshlrev_b32 v116, 4, v116\n" \
    "v_dual_fmac_f32 v128, v146, v137 :: v_dual_lshlrev_b32 v123, 4, v123\n" \
    "v_dual_fmac_f32 v129, v147, v136 :: v_dual_lshlrev_b32 v122, 4, v122\n" \
    "v_dual_fmac_f32 v130, v151, v136 :: v_dual_lshlrev_b32 v121, 4, v121\n" \
    "v_dual_fmac_f32 v131, v150, v137 :: v_dual_lshlrev_b32 v120, 4, v120\n" \
    "global_load_b128 v[136:139], v153, %[s1] offset:256\n" \
    "v_permlane16_b32 v114, v145, 0x88888888, 0x88888888\n" \
    "v_permlane16_b32 v115, v145, 0x99999999, 0x99999999\n" \
    "v_permlane16_b32 v143, v145, 0xaaaaaaaa, 0xaaaaaaaa\n" \
    "v_permlane16_b32 v142, v145, 0xbbbbbbbb, 0xbbbbbbbb\n" \
    "v_permlane16_b32 v146, v145, 0xcccccccc, 0xcccccccc\n" \
    "v_permlane16_b32 v147, v145, 0xdddddddd, 0xdddddddd\n" \
    "v_permlane16_b32 v151, v145, 0xeeeeeeee, 0xeeeeeeee\n" \
    "v_permlane16_b32 v150, v145, 0xffffffff, 0xffffffff\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[97:98], v[65:66], v[116:123] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[99:100], v[67:68], v[116:123] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[101:102], v[69:70], v[116:123] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[103:104], v[71:72], v[116:123] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[105:106], v[73:74], v[116:123] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[107:108], v[75:76], v[116:123] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[109:110], v[77:78], v[116:123] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[111:112], v[79:80], v[116:123] neg_lo:[0,0,0]\n" \
    "ds_load_b128 v[65:68], v149 offset:22528\n" \
    "ds_load_b128 v[69:72], v149 offset:23040\n" \
    "ds_load_b128 v[73:76], v149 offset:23552\n" \
    "ds_load_b128 v[77:80], v149 offset:24064\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v25, v155, v124 :: v_dual_sub_f32 v118, %[c0], v118\n" \
    "v_dual_fmac_f32 v26, v0, v125 :: v_dual_sub_f32 v119, %[c0], v119\n" \
    "v_dual_fmac_f32 v27, v113, v126 :: v_dual_sub_f32 v116, %[c0], v116\n" \
    "v_dual_fmac_f32 v28, v154, v127 :: v_dual_sub_f32 v117, %[c0], v117\n" \
    "v_dual_fmac_f32 v29, v159, v128 :: v_dual_sub_f32 v122, %[c0], v122\n" \
    "v_dual_fmac_f32 v30, v140, v129 :: v_dual_sub_f32 v123, %[c0], v123\n" \
    "v_dual_fmac_f32 v31, v141, v130 :: v_dual_sub_f32 v120, %[c0], v120\n" \
    "v_dual_fmac_f32 v32, v158, v131 :: v_dual_sub_f32 v121, %[c0], v121\n" \
    "v_permlane16_b32 v155, v144, 0x88888888, 0x88888888\n" \
    "v_permlane16_b32 v0, v144, 0x99999999, 0x99999999\n" \
    "v_permlane16_b32 v113, v144, 0xaaaaaaaa, 0xaaaaaaaa\n" \
    "v_permlane16_b32 v154, v144, 0xbbbbbbbb, 0xbbbbbbbb\n" \
    "v_permlane16_b32 v159, v144, 0xcccccccc, 0xcccccccc\n" \
    "v_permlane16_b32 v140, v144, 0xdddddddd, 0xdddddddd\n" \
    "v_permlane16_b32 v141, v144, 0xeeeeeeee, 0xeeeeeeee\n" \
    "v_permlane16_b32 v158, v144, 0xffffffff, 0xffffffff\n" \
    "s_wait_loadcnt 0x1\n" \
    "v_dual_mul_f32 v116, v116, v134 :: v_dual_mul_f32 v119, v134, v119\n" \
    "v_dual_mul_f32 v118, v118, v135 :: v_dual_mul_f32 v117, v135, v117\n" \
    "v_dual_mul_f32 v120, v120, v134 :: v_dual_mul_f32 v123, v134, v123\n" \
    "v_dual_mul_f32 v122, v122, v135 :: v_dual_mul_f32 v121, v135, v121\n" \
    "s_cmp_eq_u32 %[n], 1\n" \
    "s_cbranch_scc1 .Lglp_5_%=\n" \
    "s_barrier_wait -1\n" \
    "ds_store_b128 v152, v[33:36] offset:0\n" \
    "ds_store_b128 v152, v[37:40] offset:4096\n" \
    "ds_store_b128 v152, v[41:44] offset:8192\n" \
    "ds_store_b128 v152, v[45:48] offset:12288\n" \
    "global_load_b128 v[33:36], v152, %[x1] offset:0\n" \
    "global_load_b128 v[37:40], v152, %[x1] offset:4096\n" \
    "global_load_b128 v[41:44], v152, %[x1] offset:8192\n" \
    "global_load_b128 v[45:48], v152, %[x1] offset:12288\n" \
    ".Lglp_5_%=:\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[97:98], v[49:50], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[99:100], v[51:52], v[124:131] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[101:102], v[53:54], v[124:131] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[103:104], v[55:56], v[124:131] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[105:106], v[57:58], v[124:131] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[107:108], v[59:60], v[124:131] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[109:110], v[61:62], v[124:131] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[111:112], v[63:64], v[124:131] neg_lo:[0,1,0]\n" \
    "ds_load_b128 v[49:52], v149 offset:24576\n" \
    "ds_load_b128 v[53:56], v149 offset:25088\n" \
    "ds_load_b128 v[57:60], v149 offset:25600\n" \
    "ds_load_b128 v[61:64], v149 offset:26112\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v116, v114, v133 :: v_dual_lshlrev_b32 v127, 4, v127\n" \
    "v_dual_fmac_f32 v117, v115, v132 :: v_dual_lshlrev_b32 v126, 4, v126\n" \
    "v_dual_fmac_f32 v118, v143, v132 :: v_dual_lshlrev_b32 v125, 4, v125\n" \
    "v_dual_fmac_f32 v119, v142, v133 :: v_dual_lshlrev_b32 v124, 4, v124\n" \
    "v_dual_fmac_f32 v120, v146, v133 :: v_dual_lshlrev_b32 v131, 4, v131\n" \
    "v_dual_fmac_f32 v121, v147, v132 :: v_dual_lshlrev_b32 v130, 4, v130\n" \
    "v_dual_fmac_f32 v122, v151, v132 :: v_dual_lshlrev_b32 v129, 4, v129\n" \
    "v_dual_fmac_f32 v123, v150, v133 :: v_dual_lshlrev_b32 v128, 4, v128\n" \
    "global_load_b128 v[132:135], v153, %[s1] offset:512\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[97:98], v[65:66], v[124:131] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[99:100], v[67:68], v[124:131] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[101:102], v[69:70], v[124:131] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[103:104], v[71:72], v[124:131] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[105:106], v[73:74], v[124:131] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[107:108], v[75:76], v[124:131] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[109:110], v[77:78], v[124:131] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[111:112], v[79:80], v[124:131] neg_lo:[0,0,0]\n" \
    "ds_load_b128 v[65:68], v149 offset:26624\n" \
    "ds_load_b128 v[69:72], v149 offset:27136\n" \
    "ds_load_b128 v[73:76], v149 offset:27648\n" \
    "ds_load_b128 v[77:80], v149 offset:28160\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v1, v155, v116 :: v_dual_sub_f32 v126, %[c0], v126\n" \
    "v_dual_fmac_f32 v2, v0, v117 :: v_dual_sub_f32 v127, %[c0], v127\n" \
    "v_dual_fmac_f32 v3, v113, v118 :: v_dual_sub_f32 v124, %[c0], v124\n" \
    "v_dual_fmac_f32 v4, v154, v119 :: v_dual_sub_f32 v125, %[c0], v125\n" \
    "v_dual_fmac_f32 v5, v159, v120 :: v_dual_sub_f32 v130, %[c0], v130\n" \
    "v_dual_fmac_f32 v6, v140, v121 :: v_dual_sub_f32 v131, %[c0], v131\n" \
    "v_dual_fmac_f32 v7, v141, v122 :: v_dual_sub_f32 v128, %[c0], v128\n" \
    "v_dual_fmac_f32 v8, v158, v123 :: v_dual_sub_f32 v129, %[c0], v129\n" \
    "s_wait_loadcnt 0x1\n" \
    "v_dual_mul_f32 v124, v124, v138 :: v_dual_mul_f32 v127, v138, v127\n" \
    "v_dual_mul_f32 v126, v126, v139 :: v_dual_mul_f32 v125, v139, v125\n" \
    "v_dual_mul_f32 v128, v128, v138 :: v_dual_mul_f32 v131, v138, v131\n" \
    "v_dual_mul_f32 v130, v130, v139 :: v_dual_mul_f32 v129, v139, v129\n" \
    "s_cmp_eq_u32 %[n], 1\n" \
    "s_cbranch_scc1 .Lglp_6_%=\n" \
    "s_wait_dscnt 0x8\n" \
    "s_barrier_signal -1\n" \
    ".Lglp_6_%=:\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[97:98], v[49:50], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[99:100], v[51:52], v[116:123] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[101:102], v[53:54], v[116:123] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[103:104], v[55:56], v[116:123] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[105:106], v[57:58], v[116:123] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[107:108], v[59:60], v[116:123] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[109:110], v[61:62], v[116:123] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[111:112], v[63:64], v[116:123] neg_lo:[0,1,0]\n" \
    "ds_load_b128 v[49:52], v149 offset:28672\n" \
    "ds_load_b128 v[53:56], v149 offset:29184\n" \
    "ds_load_b128 v[57:60], v149 offset:29696\n" \
    "ds_load_b128 v[61:64], v149 offset:30208\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v124, v114, v137 :: v_dual_lshlrev_b32 v119, 4, v119\n" \
    "v_dual_fmac_f32 v125, v115, v136 :: v_dual_lshlrev_b32 v118, 4, v118\n" \
    "v_dual_fmac_f32 v126, v143, v136 :: v_dual_lshlrev_b32 v117, 4, v117\n" \
    "v_dual_fmac_f32 v127, v142, v137 :: v_dual_lshlrev_b32 v116, 4, v116\n" \
    "v_dual_fmac_f32 v128, v146, v137 :: v_dual_lshlrev_b32 v123, 4, v123\n" \
    "v_dual_fmac_f32 v129, v147, v136 :: v_dual_lshlrev_b32 v122, 4, v122\n" \
    "v_dual_fmac_f32 v130, v151, v136 :: v_dual_lshlrev_b32 v121, 4, v121\n" \
    "v_dual_fmac_f32 v131, v150, v137 :: v_dual_lshlrev_b32 v120, 4, v120\n" \
    "global_load_b128 v[136:139], v153, %[s1] offset:768\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[97:98], v[65:66], v[116:123] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[99:100], v[67:68], v[116:123] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[101:102], v[69:70], v[116:123] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[103:104], v[71:72], v[116:123] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[105:106], v[73:74], v[116:123] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[107:108], v[75:76], v[116:123] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[109:110], v[77:78], v[116:123] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[116:123], v[111:112], v[79:80], v[116:123] neg_lo:[0,0,0]\n" \
    "ds_load_b128 v[65:68], v149 offset:30720\n" \
    "ds_load_b128 v[69:72], v149 offset:31232\n" \
    "ds_load_b128 v[73:76], v149 offset:31744\n" \
    "ds_load_b128 v[77:80], v149 offset:32256\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v9, v155, v124 :: v_dual_sub_f32 v118, %[c0], v118\n" \
    "v_dual_fmac_f32 v10, v0, v125 :: v_dual_sub_f32 v119, %[c0], v119\n" \
    "v_dual_fmac_f32 v11, v113, v126 :: v_dual_sub_f32 v116, %[c0], v116\n" \
    "v_dual_fmac_f32 v12, v154, v127 :: v_dual_sub_f32 v117, %[c0], v117\n" \
    "v_dual_fmac_f32 v13, v159, v128 :: v_dual_sub_f32 v122, %[c0], v122\n" \
    "v_dual_fmac_f32 v14, v140, v129 :: v_dual_sub_f32 v123, %[c0], v123\n" \
    "v_dual_fmac_f32 v15, v141, v130 :: v_dual_sub_f32 v120, %[c0], v120\n" \
    "v_dual_fmac_f32 v16, v158, v131 :: v_dual_sub_f32 v121, %[c0], v121\n" \
    "s_wait_loadcnt 0x1\n" \
    "v_dual_mul_f32 v116, v116, v134 :: v_dual_mul_f32 v119, v134, v119\n" \
    "v_dual_mul_f32 v118, v118, v135 :: v_dual_mul_f32 v117, v135, v117\n" \
    "v_dual_mul_f32 v120, v120, v134 :: v_dual_mul_f32 v123, v134, v123\n" \
    "v_dual_mul_f32 v122, v122, v135 :: v_dual_mul_f32 v121, v135, v121\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[97:98], v[49:50], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[99:100], v[51:52], v[124:131] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[101:102], v[53:54], v[124:131] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[103:104], v[55:56], v[124:131] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[105:106], v[57:58], v[124:131] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[107:108], v[59:60], v[124:131] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[109:110], v[61:62], v[124:131] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[111:112], v[63:64], v[124:131] neg_lo:[0,1,0]\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v116, v114, v133 :: v_dual_lshlrev_b32 v127, 4, v127\n" \
    "v_dual_fmac_f32 v117, v115, v132 :: v_dual_lshlrev_b32 v126, 4, v126\n" \
    "v_dual_fmac_f32 v118, v143, v132 :: v_dual_lshlrev_b32 v125, 4, v125\n" \
    "v_dual_fmac_f32 v119, v142, v133 :: v_dual_lshlrev_b32 v124, 4, v124\n" \
    "v_dual_fmac_f32 v120, v146, v133 :: v_dual_lshlrev_b32 v131, 4, v131\n" \
    "v_dual_fmac_f32 v121, v147, v132 :: v_dual_lshlrev_b32 v130, 4, v130\n" \
    "v_dual_fmac_f32 v122, v151, v132 :: v_dual_lshlrev_b32 v129, 4, v129\n" \
    "v_dual_fmac_f32 v123, v150, v133 :: v_dual_lshlrev_b32 v128, 4, v128\n" \
    "s_cmp_eq_u32 %[n], 1\n" \
    "s_cbranch_scc1 .Lglp_7_%=\n" \
    "global_load_b128 v[132:135], v153, %[s0] offset:0\n" \
    "s_barrier_wait -1\n" \
    "s_wait_dscnt 0x0\n" \
    "s_barrier_signal -1\n" \
    "ds_load_b128 v[49:52], v149 offset:0\n" \
    "ds_load_b128 v[53:56], v149 offset:512\n" \
    "ds_load_b128 v[57:60], v149 offset:1024\n" \
    "ds_load_b128 v[61:64], v149 offset:1536\n" \
    ".Lglp_7_%=:\n" \
    "s_wait_dscnt 0x3\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[97:98], v[65:66], v[124:131] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[99:100], v[67:68], v[124:131] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x2\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[101:102], v[69:70], v[124:131] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[103:104], v[71:72], v[124:131] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x1\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[105:106], v[73:74], v[124:131] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[107:108], v[75:76], v[124:131] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x0\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[109:110], v[77:78], v[124:131] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[124:131], v[111:112], v[79:80], v[124:131] neg_lo:[0,0,0]\n" \
    "s_cmp_eq_u32 %[n], 1\n" \
    "s_cbranch_scc1 .Lglp_8_%=\n" \
    "global_load_b128 v[97:100], v149, %[w0] offset:2176\n" \
    "global_load_b128 v[101:104], v149, %[w0] offset:2688\n" \
    "global_load_b128 v[105:108], v149, %[w0] offset:3200\n" \
    "global_load_b128 v[109:112], v149, %[w0] offset:3712\n" \
    "ds_load_b128 v[65:68], v149 offset:2048\n" \
    "ds_load_b128 v[69:72], v149 offset:2560\n" \
    "ds_load_b128 v[73:76], v149 offset:3072\n" \
    "ds_load_b128 v[77:80], v149 offset:3584\n" \
    ".Lglp_8_%=:\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v17, v155, v116 :: v_dual_sub_f32 v126, %[c0], v126\n" \
    "v_dual_fmac_f32 v18, v0, v117 :: v_dual_sub_f32 v127, %[c0], v127\n" \
    "v_dual_fmac_f32 v19, v113, v118 :: v_dual_sub_f32 v124, %[c0], v124\n" \
    "v_dual_fmac_f32 v20, v154, v119 :: v_dual_sub_f32 v125, %[c0], v125\n" \
    "v_dual_fmac_f32 v21, v159, v120 :: v_dual_sub_f32 v130, %[c0], v130\n" \
    "v_dual_fmac_f32 v22, v140, v121 :: v_dual_sub_f32 v131, %[c0], v131\n" \
    "v_dual_fmac_f32 v23, v141, v122 :: v_dual_sub_f32 v128, %[c0], v128\n" \
    "v_dual_fmac_f32 v24, v158, v123 :: v_dual_sub_f32 v129, %[c0], v129\n" \
    "s_wait_loadcnt 0x0\n" \
    "v_dual_mul_f32 v124, v124, v138 :: v_dual_mul_f32 v127, v138, v127\n" \
    "v_dual_mul_f32 v126, v126, v139 :: v_dual_mul_f32 v125, v139, v125\n" \
    "v_dual_mul_f32 v128, v128, v138 :: v_dual_mul_f32 v131, v138, v131\n" \
    "v_dual_mul_f32 v130, v130, v139 :: v_dual_mul_f32 v129, v139, v129\n" \
    "s_add_nc_u64 %[x0], %[x0], %[xstep]\n" \
    "s_add_nc_u64 %[s1], %[s1], %[sstep]\n" \
    "s_add_nc_u64 %[w0], %[w0], 4224\n" \
    "s_sub_co_i32 %[n], %[n], 1\n" \
    "s_wait_alu depctr_sa_sdst(0)\n" \
    "s_cmp_lg_u32 %[n], 0\n" \
    "s_cbranch_scc1 .Lglp_next_%=\n" \
    "v_fmac_f32_e32 v124, v114, v137\n" \
    "v_fmac_f32_e32 v125, v115, v136\n" \
    "v_fmac_f32_e32 v126, v143, v136\n" \
    "v_fmac_f32_e32 v127, v142, v137\n" \
    "v_fmac_f32_e32 v128, v146, v137\n" \
    "v_fmac_f32_e32 v129, v147, v136\n" \
    "v_fmac_f32_e32 v130, v151, v136\n" \
    "v_fmac_f32_e32 v131, v150, v137\n" \
    "v_fmac_f32_e32 v25, v155, v124\n" \
    "v_fmac_f32_e32 v26, v0, v125\n" \
    "v_fmac_f32_e32 v27, v113, v126\n" \
    "v_fmac_f32_e32 v28, v154, v127\n" \
    "v_fmac_f32_e32 v29, v159, v128\n" \
    "v_fmac_f32_e32 v30, v140, v129\n" \
    "v_fmac_f32_e32 v31, v141, v130\n" \
    "v_fmac_f32_e32 v32, v158, v131\n"
#else
#define GLIMMER_LOOP_1 ""
#endif

#define GLIMMER_LOOP_2_SUMS(F) "=&{v[1:8]}"(F[0][0]), "=&{v[9:16]}"(F[0][1]), "=&{v[17:24]}"(F[0][2]), "=&{v[25:32]}"(F[0][3]), "=&{v[33:40]}"(F[1][0]), "=&{v[41:48]}"(F[1][1]), "=&{v[49:56]}"(F[1][2]), "=&{v[57:64]}"(F[1][3])
#define GLIMMER_LOOP_2_LANES(A) "{v220}"((A).lane16), "{v221}"((A).thread16), "{v224}"((A).token16), "{v225}"((A).lane4)
#define GLIMMER_LOOP_2_CLOBBERS \
    "v0", "v65", "v66", "v67", "v68", "v69", "v70", "v71", "v72", "v73", "v74", "v75", "v76", "v77", "v78", "v79", \
    "v80", "v81", "v82", "v83", "v84", "v85", "v86", "v87", "v88", "v89", "v90", "v91", "v92", "v93", "v94", "v95", \
    "v96", "v97", "v98", "v99", "v100", "v101", "v102", "v103", "v104", "v105", "v106", "v107", "v108", "v109", "v110", "v111", \
    "v112", "v113", "v114", "v115", "v116", "v117", "v118", "v119", "v120", "v121", "v122", "v123", "v124", "v125", "v126", "v127", \
    "v128", "v129", "v130", "v131", "v132", "v133", "v134", "v135", "v136", "v137", "v138", "v139", "v140", "v141", "v142", "v143", \
    "v144", "v145", "v146", "v147", "v148", "v149", "v150", "v151", "v152", "v153", "v154", "v155", "v156", "v157", "v158", "v159", \
    "v160", "v161", "v162", "v163", "v164", "v165", "v166", "v167", "v168", "v169", "v170", "v171", "v172", "v173", "v174", "v175", \
    "v176", "v177", "v178", "v179", "v180", "v181", "v182", "v183", "v184", "v185", "v186", "v187", "v188", "v189", "v190", "v191", \
    "v192", "v193", "v194", "v195", "v196", "v197", "v198", "v199", "v200", "v201", "v202", "v203", "v204", "v205", "v206", "v207", \
    "v208", "v209", "v210", "v211", "v212", "v213", "v214", "v215", "v216", "v217", "v218", "v219", "v222", "v223", "v226", "v227", \
    "v230", "v231", "v234", "v235", "v238", "v239"
#if __HIP_DEVICE_COMPILE__
#define GLIMMER_LOOP_2 \
    "global_load_b128 v[65:68], v221, %[x0] offset:0\n" \
    "global_load_b128 v[69:72], v221, %[x0] offset:4096\n" \
    "global_load_b128 v[105:108], v220, %[w0] offset:128\n" \
    "global_load_b128 v[109:112], v220, %[w0] offset:640\n" \
    "global_load_b128 v[113:116], v220, %[w0] offset:1152\n" \
    "global_load_b128 v[117:120], v220, %[w0] offset:1664\n" \
    "global_load_b128 v[121:124], v220, %[w1] offset:128\n" \
    "global_load_b128 v[125:128], v220, %[w1] offset:640\n" \
    "global_load_b128 v[129:132], v220, %[w1] offset:1152\n" \
    "global_load_b128 v[133:136], v220, %[w1] offset:1664\n" \
    "global_load_b32 v216, v225, %[w0] offset:0\n" \
    "global_load_b32 v217, v225, %[w1] offset:0\n" \
    "global_load_b128 v[188:191], v224, %[s0] offset:0\n" \
    "v_dual_mov_b32 v2, 0 :: v_dual_mov_b32 v1, 0\n" \
    "v_dual_mov_b32 v4, 0 :: v_dual_mov_b32 v3, 0\n" \
    "v_dual_mov_b32 v6, 0 :: v_dual_mov_b32 v5, 0\n" \
    "v_dual_mov_b32 v8, 0 :: v_dual_mov_b32 v7, 0\n" \
    "v_dual_mov_b32 v10, 0 :: v_dual_mov_b32 v9, 0\n" \
    "v_dual_mov_b32 v12, 0 :: v_dual_mov_b32 v11, 0\n" \
    "v_dual_mov_b32 v14, 0 :: v_dual_mov_b32 v13, 0\n" \
    "v_dual_mov_b32 v16, 0 :: v_dual_mov_b32 v15, 0\n" \
    "v_dual_mov_b32 v18, 0 :: v_dual_mov_b32 v17, 0\n" \
    "v_dual_mov_b32 v20, 0 :: v_dual_mov_b32 v19, 0\n" \
    "v_dual_mov_b32 v22, 0 :: v_dual_mov_b32 v21, 0\n" \
    "v_dual_mov_b32 v24, 0 :: v_dual_mov_b32 v23, 0\n" \
    "v_dual_mov_b32 v26, 0 :: v_dual_mov_b32 v25, 0\n" \
    "v_dual_mov_b32 v28, 0 :: v_dual_mov_b32 v27, 0\n" \
    "v_dual_mov_b32 v30, 0 :: v_dual_mov_b32 v29, 0\n" \
    "v_dual_mov_b32 v32, 0 :: v_dual_mov_b32 v31, 0\n" \
    "v_dual_mov_b32 v34, 0 :: v_dual_mov_b32 v33, 0\n" \
    "v_dual_mov_b32 v36, 0 :: v_dual_mov_b32 v35, 0\n" \
    "v_dual_mov_b32 v38, 0 :: v_dual_mov_b32 v37, 0\n" \
    "v_dual_mov_b32 v40, 0 :: v_dual_mov_b32 v39, 0\n" \
    "v_dual_mov_b32 v42, 0 :: v_dual_mov_b32 v41, 0\n" \
    "v_dual_mov_b32 v44, 0 :: v_dual_mov_b32 v43, 0\n" \
    "v_dual_mov_b32 v46, 0 :: v_dual_mov_b32 v45, 0\n" \
    "v_dual_mov_b32 v48, 0 :: v_dual_mov_b32 v47, 0\n" \
    "v_dual_mov_b32 v50, 0 :: v_dual_mov_b32 v49, 0\n" \
    "v_dual_mov_b32 v52, 0 :: v_dual_mov_b32 v51, 0\n" \
    "v_dual_mov_b32 v54, 0 :: v_dual_mov_b32 v53, 0\n" \
    "v_dual_mov_b32 v56, 0 :: v_dual_mov_b32 v55, 0\n" \
    "v_dual_mov_b32 v58, 0 :: v_dual_mov_b32 v57, 0\n" \
    "v_dual_mov_b32 v60, 0 :: v_dual_mov_b32 v59, 0\n" \
    "v_dual_mov_b32 v62, 0 :: v_dual_mov_b32 v61, 0\n" \
    "v_dual_mov_b32 v64, 0 :: v_dual_mov_b32 v63, 0\n" \
    "v_dual_mov_b32 v180, 0 :: v_dual_mov_b32 v181, 0\n" \
    "v_dual_mov_b32 v182, 0 :: v_dual_mov_b32 v183, 0\n" \
    "v_dual_mov_b32 v184, 0 :: v_dual_mov_b32 v185, 0\n" \
    "v_dual_mov_b32 v186, 0 :: v_dual_mov_b32 v187, 0\n" \
    "v_dual_mov_b32 v192, 0 :: v_dual_mov_b32 v193, 0\n" \
    "v_dual_mov_b32 v194, 0 :: v_dual_mov_b32 v195, 0\n" \
    "v_dual_mov_b32 v200, 0 :: v_dual_mov_b32 v201, 0\n" \
    "v_dual_mov_b32 v204, 0 :: v_dual_mov_b32 v205, 0\n" \
    "v_dual_mov_b32 v218, 0 :: v_dual_mov_b32 v219, 0\n" \
    "v_dual_mov_b32 v222, 0 :: v_dual_mov_b32 v223, 0\n" \
    "v_dual_mov_b32 v226, 0 :: v_dual_mov_b32 v227, 0\n" \
    "v_dual_mov_b32 v230, 0 :: v_dual_mov_b32 v231, 0\n" \
    "v_dual_mov_b32 v234, 0 :: v_dual_mov_b32 v235, 0\n" \
    "v_dual_mov_b32 v238, 0 :: v_dual_mov_b32 v239, 0\n" \
    "s_wait_loadcnt 0xc\n" \
    "ds_store_b128 v221, v[65:68] offset:0\n" \
    "s_wait_loadcnt 0xb\n" \
    "ds_store_b128 v221, v[69:72] offset:4096\n" \
    "global_load_b128 v[65:68], v221, %[x0] offset:8192\n" \
    "global_load_b128 v[69:72], v221, %[x0] offset:12288\n" \
    "s_wait_loadcnt 0x1\n" \
    "ds_store_b128 v221, v[65:68] offset:8192\n" \
    "s_wait_loadcnt 0x0\n" \
    "ds_store_b128 v221, v[69:72] offset:12288\n" \
    "global_load_b128 v[65:68], v221, %[x1] offset:0\n" \
    "global_load_b128 v[69:72], v221, %[x1] offset:4096\n" \
    "global_load_b128 v[137:140], v220, %[w0] offset:2176\n" \
    "global_load_b128 v[141:144], v220, %[w0] offset:2688\n" \
    "global_load_b128 v[145:148], v220, %[w0] offset:3200\n" \
    "global_load_b128 v[149:152], v220, %[w0] offset:3712\n" \
    "global_load_b128 v[153:156], v220, %[w1] offset:2176\n" \
    "global_load_b128 v[157:160], v220, %[w1] offset:2688\n" \
    "global_load_b128 v[161:164], v220, %[w1] offset:3200\n" \
    "global_load_b128 v[165:168], v220, %[w1] offset:3712\n" \
    "s_add_nc_u64 %[x0], %[x0], %[xstep]\n" \
    "s_add_nc_u64 %[w0], %[w0], 4224\n" \
    "s_add_nc_u64 %[w1], %[w1], 4224\n" \
    "s_wait_alu depctr_sa_sdst(0)\n" \
    "s_wait_dscnt 0x0\n" \
    "s_barrier_signal -1\n" \
    "s_barrier_wait -1\n" \
    "s_barrier_signal -1\n" \
    "ds_load_b128 v[73:76], v220 offset:0\n" \
    "ds_load_b128 v[77:80], v220 offset:512\n" \
    "ds_load_b128 v[81:84], v220 offset:1024\n" \
    "ds_load_b128 v[85:88], v220 offset:1536\n" \
    "ds_load_b128 v[89:92], v220 offset:2048\n" \
    "ds_load_b128 v[93:96], v220 offset:2560\n" \
    "ds_load_b128 v[97:100], v220 offset:3072\n" \
    "ds_load_b128 v[101:104], v220 offset:3584\n" \
    ".p2align 6\n" \
    ".Lglp_next_%=:\n" \
    "v_fma_mix_f32 v208, v216, 1.0, 0 op_sel_hi:[1,0,0]\n" \
    "v_fma_mix_f32 v209, v216, 1.0, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]\n" \
    "v_fma_mix_f32 v212, v217, 1.0, 0 op_sel_hi:[1,0,0]\n" \
    "v_fma_mix_f32 v213, v217, 1.0, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]\n" \
    "s_cmp_eq_u32 %[n], 1\n" \
    "s_cbranch_scc1 .Lglp_1_%=\n" \
    "global_load_b32 v216, v225, %[w0] offset:0\n" \
    "global_load_b32 v217, v225, %[w1] offset:0\n" \
    ".Lglp_1_%=:\n" \
    "v_permlane16_b32 v170, v209, 0, 0\n" \
    "v_permlane16_b32 v171, v209, 0x11111111, 0x11111111\n" \
    "v_permlane16_b32 v199, v209, 0x22222222, 0x22222222\n" \
    "v_permlane16_b32 v198, v209, 0x33333333, 0x33333333\n" \
    "v_permlane16_b32 v202, v209, 0x44444444, 0x44444444\n" \
    "v_permlane16_b32 v203, v209, 0x55555555, 0x55555555\n" \
    "v_permlane16_b32 v207, v209, 0x66666666, 0x66666666\n" \
    "v_permlane16_b32 v206, v209, 0x77777777, 0x77777777\n" \
    "v_permlane16_b32 v211, v208, 0, 0\n" \
    "v_permlane16_b32 v0, v208, 0x11111111, 0x11111111\n" \
    "v_permlane16_b32 v169, v208, 0x22222222, 0x22222222\n" \
    "v_permlane16_b32 v210, v208, 0x33333333, 0x33333333\n" \
    "v_permlane16_b32 v215, v208, 0x44444444, 0x44444444\n" \
    "v_permlane16_b32 v196, v208, 0x55555555, 0x55555555\n" \
    "v_permlane16_b32 v197, v208, 0x66666666, 0x66666666\n" \
    "v_permlane16_b32 v214, v208, 0x77777777, 0x77777777\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[105:106], v[73:74], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[107:108], v[75:76], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[109:110], v[77:78], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[111:112], v[79:80], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[113:114], v[81:82], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[115:116], v[83:84], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[117:118], v[85:86], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[119:120], v[87:88], v[172:179] neg_lo:[0,1,0]\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v180, v218, v193 :: v_dual_lshlrev_b32 v175, 4, v175\n" \
    "v_dual_fmac_f32 v181, v219, v192 :: v_dual_lshlrev_b32 v174, 4, v174\n" \
    "v_dual_fmac_f32 v182, v223, v192 :: v_dual_lshlrev_b32 v173, 4, v173\n" \
    "v_dual_fmac_f32 v183, v222, v193 :: v_dual_lshlrev_b32 v172, 4, v172\n" \
    "v_dual_fmac_f32 v184, v226, v193 :: v_dual_lshlrev_b32 v179, 4, v179\n" \
    "v_dual_fmac_f32 v185, v227, v192 :: v_dual_lshlrev_b32 v178, 4, v178\n" \
    "v_dual_fmac_f32 v186, v231, v192 :: v_dual_lshlrev_b32 v177, 4, v177\n" \
    "v_dual_fmac_f32 v187, v230, v193 :: v_dual_lshlrev_b32 v176, 4, v176\n" \
    "global_load_b128 v[192:195], v224, %[s0] offset:256\n" \
    "v_permlane16_b32 v218, v213, 0, 0\n" \
    "v_permlane16_b32 v219, v213, 0x11111111, 0x11111111\n" \
    "v_permlane16_b32 v223, v213, 0x22222222, 0x22222222\n" \
    "v_permlane16_b32 v222, v213, 0x33333333, 0x33333333\n" \
    "v_permlane16_b32 v226, v213, 0x44444444, 0x44444444\n" \
    "v_permlane16_b32 v227, v213, 0x55555555, 0x55555555\n" \
    "v_permlane16_b32 v231, v213, 0x66666666, 0x66666666\n" \
    "v_permlane16_b32 v230, v213, 0x77777777, 0x77777777\n" \
    "s_wait_dscnt 0x3\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[105:106], v[89:90], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[107:108], v[91:92], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x2\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[109:110], v[93:94], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[111:112], v[95:96], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x1\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[113:114], v[97:98], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[115:116], v[99:100], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x0\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[117:118], v[101:102], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[119:120], v[103:104], v[172:179] neg_lo:[0,0,0]\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v57, v235, v180 :: v_dual_sub_f32 v174, %[c0], v174\n" \
    "v_dual_fmac_f32 v58, v200, v181 :: v_dual_sub_f32 v175, %[c0], v175\n" \
    "v_dual_fmac_f32 v59, v201, v182 :: v_dual_sub_f32 v172, %[c0], v172\n" \
    "v_dual_fmac_f32 v60, v234, v183 :: v_dual_sub_f32 v173, %[c0], v173\n" \
    "v_dual_fmac_f32 v61, v239, v184 :: v_dual_sub_f32 v178, %[c0], v178\n" \
    "v_dual_fmac_f32 v62, v204, v185 :: v_dual_sub_f32 v179, %[c0], v179\n" \
    "v_dual_fmac_f32 v63, v205, v186 :: v_dual_sub_f32 v176, %[c0], v176\n" \
    "v_dual_fmac_f32 v64, v238, v187 :: v_dual_sub_f32 v177, %[c0], v177\n" \
    "v_permlane16_b32 v235, v212, 0, 0\n" \
    "v_permlane16_b32 v200, v212, 0x11111111, 0x11111111\n" \
    "v_permlane16_b32 v201, v212, 0x22222222, 0x22222222\n" \
    "v_permlane16_b32 v234, v212, 0x33333333, 0x33333333\n" \
    "v_permlane16_b32 v239, v212, 0x44444444, 0x44444444\n" \
    "v_permlane16_b32 v204, v212, 0x55555555, 0x55555555\n" \
    "v_permlane16_b32 v205, v212, 0x66666666, 0x66666666\n" \
    "v_permlane16_b32 v238, v212, 0x77777777, 0x77777777\n" \
    "v_dual_mul_f32 v172, v172, v190 :: v_dual_mul_f32 v175, v190, v175\n" \
    "v_dual_mul_f32 v174, v174, v191 :: v_dual_mul_f32 v173, v191, v173\n" \
    "v_dual_mul_f32 v176, v176, v190 :: v_dual_mul_f32 v179, v190, v179\n" \
    "v_dual_mul_f32 v178, v178, v191 :: v_dual_mul_f32 v177, v191, v177\n" \
    "s_barrier_wait -1\n" \
    "s_wait_loadcnt 0xc\n" \
    "ds_store_b128 v221, v[65:68] offset:16384\n" \
    "s_wait_loadcnt 0xb\n" \
    "ds_store_b128 v221, v[69:72] offset:20480\n" \
    "global_load_b128 v[65:68], v221, %[x1] offset:8192\n" \
    "global_load_b128 v[69:72], v221, %[x1] offset:12288\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[121:122], v[73:74], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[123:124], v[75:76], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[125:126], v[77:78], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[127:128], v[79:80], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[129:130], v[81:82], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[131:132], v[83:84], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[133:134], v[85:86], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[135:136], v[87:88], v[180:187] neg_lo:[0,1,0]\n" \
    "ds_load_b128 v[73:76], v220 offset:4096\n" \
    "ds_load_b128 v[77:80], v220 offset:4608\n" \
    "ds_load_b128 v[81:84], v220 offset:5120\n" \
    "ds_load_b128 v[85:88], v220 offset:5632\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v172, v170, v189 :: v_dual_lshlrev_b32 v183, 4, v183\n" \
    "v_dual_fmac_f32 v173, v171, v188 :: v_dual_lshlrev_b32 v182, 4, v182\n" \
    "v_dual_fmac_f32 v174, v199, v188 :: v_dual_lshlrev_b32 v181, 4, v181\n" \
    "v_dual_fmac_f32 v175, v198, v189 :: v_dual_lshlrev_b32 v180, 4, v180\n" \
    "v_dual_fmac_f32 v176, v202, v189 :: v_dual_lshlrev_b32 v187, 4, v187\n" \
    "v_dual_fmac_f32 v177, v203, v188 :: v_dual_lshlrev_b32 v186, 4, v186\n" \
    "v_dual_fmac_f32 v178, v207, v188 :: v_dual_lshlrev_b32 v185, 4, v185\n" \
    "v_dual_fmac_f32 v179, v206, v189 :: v_dual_lshlrev_b32 v184, 4, v184\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[121:122], v[89:90], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[123:124], v[91:92], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[125:126], v[93:94], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[127:128], v[95:96], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[129:130], v[97:98], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[131:132], v[99:100], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[133:134], v[101:102], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[135:136], v[103:104], v[180:187] neg_lo:[0,0,0]\n" \
    "ds_load_b128 v[89:92], v220 offset:6144\n" \
    "ds_load_b128 v[93:96], v220 offset:6656\n" \
    "ds_load_b128 v[97:100], v220 offset:7168\n" \
    "ds_load_b128 v[101:104], v220 offset:7680\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v1, v211, v172 :: v_dual_sub_f32 v182, %[c0], v182\n" \
    "v_dual_fmac_f32 v2, v0, v173 :: v_dual_sub_f32 v183, %[c0], v183\n" \
    "v_dual_fmac_f32 v3, v169, v174 :: v_dual_sub_f32 v180, %[c0], v180\n" \
    "v_dual_fmac_f32 v4, v210, v175 :: v_dual_sub_f32 v181, %[c0], v181\n" \
    "v_dual_fmac_f32 v5, v215, v176 :: v_dual_sub_f32 v186, %[c0], v186\n" \
    "v_dual_fmac_f32 v6, v196, v177 :: v_dual_sub_f32 v187, %[c0], v187\n" \
    "v_dual_fmac_f32 v7, v197, v178 :: v_dual_sub_f32 v184, %[c0], v184\n" \
    "v_dual_fmac_f32 v8, v214, v179 :: v_dual_sub_f32 v185, %[c0], v185\n" \
    "v_dual_mul_f32 v180, v180, v190 :: v_dual_mul_f32 v183, v190, v183\n" \
    "v_dual_mul_f32 v182, v182, v191 :: v_dual_mul_f32 v181, v191, v181\n" \
    "v_dual_mul_f32 v184, v184, v190 :: v_dual_mul_f32 v187, v190, v187\n" \
    "v_dual_mul_f32 v186, v186, v191 :: v_dual_mul_f32 v185, v191, v185\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[105:106], v[73:74], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[107:108], v[75:76], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[109:110], v[77:78], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[111:112], v[79:80], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[113:114], v[81:82], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[115:116], v[83:84], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[117:118], v[85:86], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[119:120], v[87:88], v[172:179] neg_lo:[0,1,0]\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v180, v218, v189 :: v_dual_lshlrev_b32 v175, 4, v175\n" \
    "v_dual_fmac_f32 v181, v219, v188 :: v_dual_lshlrev_b32 v174, 4, v174\n" \
    "v_dual_fmac_f32 v182, v223, v188 :: v_dual_lshlrev_b32 v173, 4, v173\n" \
    "v_dual_fmac_f32 v183, v222, v189 :: v_dual_lshlrev_b32 v172, 4, v172\n" \
    "v_dual_fmac_f32 v184, v226, v189 :: v_dual_lshlrev_b32 v179, 4, v179\n" \
    "v_dual_fmac_f32 v185, v227, v188 :: v_dual_lshlrev_b32 v178, 4, v178\n" \
    "v_dual_fmac_f32 v186, v231, v188 :: v_dual_lshlrev_b32 v177, 4, v177\n" \
    "v_dual_fmac_f32 v187, v230, v189 :: v_dual_lshlrev_b32 v176, 4, v176\n" \
    "global_load_b128 v[188:191], v224, %[s0] offset:512\n" \
    "s_wait_dscnt 0x3\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[105:106], v[89:90], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[107:108], v[91:92], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x2\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[109:110], v[93:94], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[111:112], v[95:96], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x1\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[113:114], v[97:98], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[115:116], v[99:100], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x0\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[117:118], v[101:102], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[119:120], v[103:104], v[172:179] neg_lo:[0,0,0]\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v33, v235, v180 :: v_dual_sub_f32 v174, %[c0], v174\n" \
    "v_dual_fmac_f32 v34, v200, v181 :: v_dual_sub_f32 v175, %[c0], v175\n" \
    "v_dual_fmac_f32 v35, v201, v182 :: v_dual_sub_f32 v172, %[c0], v172\n" \
    "v_dual_fmac_f32 v36, v234, v183 :: v_dual_sub_f32 v173, %[c0], v173\n" \
    "v_dual_fmac_f32 v37, v239, v184 :: v_dual_sub_f32 v178, %[c0], v178\n" \
    "v_dual_fmac_f32 v38, v204, v185 :: v_dual_sub_f32 v179, %[c0], v179\n" \
    "v_dual_fmac_f32 v39, v205, v186 :: v_dual_sub_f32 v176, %[c0], v176\n" \
    "v_dual_fmac_f32 v40, v238, v187 :: v_dual_sub_f32 v177, %[c0], v177\n" \
    "s_wait_loadcnt 0x3\n" \
    "v_dual_mul_f32 v172, v172, v194 :: v_dual_mul_f32 v175, v194, v175\n" \
    "v_dual_mul_f32 v174, v174, v195 :: v_dual_mul_f32 v173, v195, v173\n" \
    "v_dual_mul_f32 v176, v176, v194 :: v_dual_mul_f32 v179, v194, v179\n" \
    "v_dual_mul_f32 v178, v178, v195 :: v_dual_mul_f32 v177, v195, v177\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[121:122], v[73:74], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[123:124], v[75:76], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[125:126], v[77:78], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[127:128], v[79:80], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[129:130], v[81:82], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[131:132], v[83:84], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[133:134], v[85:86], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[135:136], v[87:88], v[180:187] neg_lo:[0,1,0]\n" \
    "ds_load_b128 v[73:76], v220 offset:8192\n" \
    "ds_load_b128 v[77:80], v220 offset:8704\n" \
    "ds_load_b128 v[81:84], v220 offset:9216\n" \
    "ds_load_b128 v[85:88], v220 offset:9728\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v172, v170, v193 :: v_dual_lshlrev_b32 v183, 4, v183\n" \
    "v_dual_fmac_f32 v173, v171, v192 :: v_dual_lshlrev_b32 v182, 4, v182\n" \
    "v_dual_fmac_f32 v174, v199, v192 :: v_dual_lshlrev_b32 v181, 4, v181\n" \
    "v_dual_fmac_f32 v175, v198, v193 :: v_dual_lshlrev_b32 v180, 4, v180\n" \
    "v_dual_fmac_f32 v176, v202, v193 :: v_dual_lshlrev_b32 v187, 4, v187\n" \
    "v_dual_fmac_f32 v177, v203, v192 :: v_dual_lshlrev_b32 v186, 4, v186\n" \
    "v_dual_fmac_f32 v178, v207, v192 :: v_dual_lshlrev_b32 v185, 4, v185\n" \
    "v_dual_fmac_f32 v179, v206, v193 :: v_dual_lshlrev_b32 v184, 4, v184\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[121:122], v[89:90], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[123:124], v[91:92], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[125:126], v[93:94], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[127:128], v[95:96], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[129:130], v[97:98], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[131:132], v[99:100], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[133:134], v[101:102], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[135:136], v[103:104], v[180:187] neg_lo:[0,0,0]\n" \
    "ds_load_b128 v[89:92], v220 offset:10240\n" \
    "ds_load_b128 v[93:96], v220 offset:10752\n" \
    "ds_load_b128 v[97:100], v220 offset:11264\n" \
    "ds_load_b128 v[101:104], v220 offset:11776\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v9, v211, v172 :: v_dual_sub_f32 v182, %[c0], v182\n" \
    "v_dual_fmac_f32 v10, v0, v173 :: v_dual_sub_f32 v183, %[c0], v183\n" \
    "v_dual_fmac_f32 v11, v169, v174 :: v_dual_sub_f32 v180, %[c0], v180\n" \
    "v_dual_fmac_f32 v12, v210, v175 :: v_dual_sub_f32 v181, %[c0], v181\n" \
    "v_dual_fmac_f32 v13, v215, v176 :: v_dual_sub_f32 v186, %[c0], v186\n" \
    "v_dual_fmac_f32 v14, v196, v177 :: v_dual_sub_f32 v187, %[c0], v187\n" \
    "v_dual_fmac_f32 v15, v197, v178 :: v_dual_sub_f32 v184, %[c0], v184\n" \
    "v_dual_fmac_f32 v16, v214, v179 :: v_dual_sub_f32 v185, %[c0], v185\n" \
    "v_dual_mul_f32 v180, v180, v194 :: v_dual_mul_f32 v183, v194, v183\n" \
    "v_dual_mul_f32 v182, v182, v195 :: v_dual_mul_f32 v181, v195, v181\n" \
    "v_dual_mul_f32 v184, v184, v194 :: v_dual_mul_f32 v187, v194, v187\n" \
    "v_dual_mul_f32 v186, v186, v195 :: v_dual_mul_f32 v185, v195, v185\n" \
    "s_wait_loadcnt 0x2\n" \
    "ds_store_b128 v221, v[65:68] offset:24576\n" \
    "s_wait_loadcnt 0x1\n" \
    "ds_store_b128 v221, v[69:72] offset:28672\n" \
    "s_cmp_eq_u32 %[n], 1\n" \
    "s_cbranch_scc1 .Lglp_2_%=\n" \
    "global_load_b128 v[65:68], v221, %[x0] offset:0\n" \
    "global_load_b128 v[69:72], v221, %[x0] offset:4096\n" \
    ".Lglp_2_%=:\n" \
    "s_wait_dscnt 0x9\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[105:106], v[73:74], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[107:108], v[75:76], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x8\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[109:110], v[77:78], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[111:112], v[79:80], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[113:114], v[81:82], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[115:116], v[83:84], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[117:118], v[85:86], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[119:120], v[87:88], v[172:179] neg_lo:[0,1,0]\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v180, v218, v193 :: v_dual_lshlrev_b32 v175, 4, v175\n" \
    "v_dual_fmac_f32 v181, v219, v192 :: v_dual_lshlrev_b32 v174, 4, v174\n" \
    "v_dual_fmac_f32 v182, v223, v192 :: v_dual_lshlrev_b32 v173, 4, v173\n" \
    "v_dual_fmac_f32 v183, v222, v193 :: v_dual_lshlrev_b32 v172, 4, v172\n" \
    "v_dual_fmac_f32 v184, v226, v193 :: v_dual_lshlrev_b32 v179, 4, v179\n" \
    "v_dual_fmac_f32 v185, v227, v192 :: v_dual_lshlrev_b32 v178, 4, v178\n" \
    "v_dual_fmac_f32 v186, v231, v192 :: v_dual_lshlrev_b32 v177, 4, v177\n" \
    "v_dual_fmac_f32 v187, v230, v193 :: v_dual_lshlrev_b32 v176, 4, v176\n" \
    "global_load_b128 v[192:195], v224, %[s0] offset:768\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[105:106], v[89:90], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[107:108], v[91:92], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[109:110], v[93:94], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[111:112], v[95:96], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x3\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[113:114], v[97:98], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[115:116], v[99:100], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x2\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[117:118], v[101:102], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[119:120], v[103:104], v[172:179] neg_lo:[0,0,0]\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v41, v235, v180 :: v_dual_sub_f32 v174, %[c0], v174\n" \
    "v_dual_fmac_f32 v42, v200, v181 :: v_dual_sub_f32 v175, %[c0], v175\n" \
    "v_dual_fmac_f32 v43, v201, v182 :: v_dual_sub_f32 v172, %[c0], v172\n" \
    "v_dual_fmac_f32 v44, v234, v183 :: v_dual_sub_f32 v173, %[c0], v173\n" \
    "v_dual_fmac_f32 v45, v239, v184 :: v_dual_sub_f32 v178, %[c0], v178\n" \
    "v_dual_fmac_f32 v46, v204, v185 :: v_dual_sub_f32 v179, %[c0], v179\n" \
    "v_dual_fmac_f32 v47, v205, v186 :: v_dual_sub_f32 v176, %[c0], v176\n" \
    "v_dual_fmac_f32 v48, v238, v187 :: v_dual_sub_f32 v177, %[c0], v177\n" \
    "s_wait_loadcnt 0x1\n" \
    "v_dual_mul_f32 v172, v172, v190 :: v_dual_mul_f32 v175, v190, v175\n" \
    "v_dual_mul_f32 v174, v174, v191 :: v_dual_mul_f32 v173, v191, v173\n" \
    "v_dual_mul_f32 v176, v176, v190 :: v_dual_mul_f32 v179, v190, v179\n" \
    "v_dual_mul_f32 v178, v178, v191 :: v_dual_mul_f32 v177, v191, v177\n" \
    "s_wait_dscnt 0x0\n" \
    "s_barrier_signal -1\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[121:122], v[73:74], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[123:124], v[75:76], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[125:126], v[77:78], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[127:128], v[79:80], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[129:130], v[81:82], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[131:132], v[83:84], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[133:134], v[85:86], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[135:136], v[87:88], v[180:187] neg_lo:[0,1,0]\n" \
    "ds_load_b128 v[73:76], v220 offset:12288\n" \
    "ds_load_b128 v[77:80], v220 offset:12800\n" \
    "ds_load_b128 v[81:84], v220 offset:13312\n" \
    "ds_load_b128 v[85:88], v220 offset:13824\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v172, v170, v189 :: v_dual_lshlrev_b32 v183, 4, v183\n" \
    "v_dual_fmac_f32 v173, v171, v188 :: v_dual_lshlrev_b32 v182, 4, v182\n" \
    "v_dual_fmac_f32 v174, v199, v188 :: v_dual_lshlrev_b32 v181, 4, v181\n" \
    "v_dual_fmac_f32 v175, v198, v189 :: v_dual_lshlrev_b32 v180, 4, v180\n" \
    "v_dual_fmac_f32 v176, v202, v189 :: v_dual_lshlrev_b32 v187, 4, v187\n" \
    "v_dual_fmac_f32 v177, v203, v188 :: v_dual_lshlrev_b32 v186, 4, v186\n" \
    "v_dual_fmac_f32 v178, v207, v188 :: v_dual_lshlrev_b32 v185, 4, v185\n" \
    "v_dual_fmac_f32 v179, v206, v189 :: v_dual_lshlrev_b32 v184, 4, v184\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[121:122], v[89:90], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[123:124], v[91:92], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[125:126], v[93:94], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[127:128], v[95:96], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[129:130], v[97:98], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[131:132], v[99:100], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[133:134], v[101:102], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[135:136], v[103:104], v[180:187] neg_lo:[0,0,0]\n" \
    "ds_load_b128 v[89:92], v220 offset:14336\n" \
    "ds_load_b128 v[93:96], v220 offset:14848\n" \
    "ds_load_b128 v[97:100], v220 offset:15360\n" \
    "ds_load_b128 v[101:104], v220 offset:15872\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v17, v211, v172 :: v_dual_sub_f32 v182, %[c0], v182\n" \
    "v_dual_fmac_f32 v18, v0, v173 :: v_dual_sub_f32 v183, %[c0], v183\n" \
    "v_dual_fmac_f32 v19, v169, v174 :: v_dual_sub_f32 v180, %[c0], v180\n" \
    "v_dual_fmac_f32 v20, v210, v175 :: v_dual_sub_f32 v181, %[c0], v181\n" \
    "v_dual_fmac_f32 v21, v215, v176 :: v_dual_sub_f32 v186, %[c0], v186\n" \
    "v_dual_fmac_f32 v22, v196, v177 :: v_dual_sub_f32 v187, %[c0], v187\n" \
    "v_dual_fmac_f32 v23, v197, v178 :: v_dual_sub_f32 v184, %[c0], v184\n" \
    "v_dual_fmac_f32 v24, v214, v179 :: v_dual_sub_f32 v185, %[c0], v185\n" \
    "v_dual_mul_f32 v180, v180, v190 :: v_dual_mul_f32 v183, v190, v183\n" \
    "v_dual_mul_f32 v182, v182, v191 :: v_dual_mul_f32 v181, v191, v181\n" \
    "v_dual_mul_f32 v184, v184, v190 :: v_dual_mul_f32 v187, v190, v187\n" \
    "v_dual_mul_f32 v186, v186, v191 :: v_dual_mul_f32 v185, v191, v185\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[105:106], v[73:74], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[107:108], v[75:76], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[109:110], v[77:78], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[111:112], v[79:80], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[113:114], v[81:82], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[115:116], v[83:84], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[117:118], v[85:86], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[119:120], v[87:88], v[172:179] neg_lo:[0,1,0]\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v180, v218, v189 :: v_dual_lshlrev_b32 v175, 4, v175\n" \
    "v_dual_fmac_f32 v181, v219, v188 :: v_dual_lshlrev_b32 v174, 4, v174\n" \
    "v_dual_fmac_f32 v182, v223, v188 :: v_dual_lshlrev_b32 v173, 4, v173\n" \
    "v_dual_fmac_f32 v183, v222, v189 :: v_dual_lshlrev_b32 v172, 4, v172\n" \
    "v_dual_fmac_f32 v184, v226, v189 :: v_dual_lshlrev_b32 v179, 4, v179\n" \
    "v_dual_fmac_f32 v185, v227, v188 :: v_dual_lshlrev_b32 v178, 4, v178\n" \
    "v_dual_fmac_f32 v186, v231, v188 :: v_dual_lshlrev_b32 v177, 4, v177\n" \
    "v_dual_fmac_f32 v187, v230, v189 :: v_dual_lshlrev_b32 v176, 4, v176\n" \
    "global_load_b128 v[188:191], v224, %[s1] offset:0\n" \
    "s_wait_dscnt 0x3\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[105:106], v[89:90], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[107:108], v[91:92], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x2\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[109:110], v[93:94], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[111:112], v[95:96], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x1\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[113:114], v[97:98], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[115:116], v[99:100], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x0\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[117:118], v[101:102], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[119:120], v[103:104], v[172:179] neg_lo:[0,0,0]\n" \
    "s_cmp_eq_u32 %[n], 1\n" \
    "s_cbranch_scc1 .Lglp_3_%=\n" \
    "global_load_b128 v[105:108], v220, %[w0] offset:128\n" \
    "global_load_b128 v[109:112], v220, %[w0] offset:640\n" \
    "global_load_b128 v[113:116], v220, %[w0] offset:1152\n" \
    "global_load_b128 v[117:120], v220, %[w0] offset:1664\n" \
    ".Lglp_3_%=:\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v49, v235, v180 :: v_dual_sub_f32 v174, %[c0], v174\n" \
    "v_dual_fmac_f32 v50, v200, v181 :: v_dual_sub_f32 v175, %[c0], v175\n" \
    "v_dual_fmac_f32 v51, v201, v182 :: v_dual_sub_f32 v172, %[c0], v172\n" \
    "v_dual_fmac_f32 v52, v234, v183 :: v_dual_sub_f32 v173, %[c0], v173\n" \
    "v_dual_fmac_f32 v53, v239, v184 :: v_dual_sub_f32 v178, %[c0], v178\n" \
    "v_dual_fmac_f32 v54, v204, v185 :: v_dual_sub_f32 v179, %[c0], v179\n" \
    "v_dual_fmac_f32 v55, v205, v186 :: v_dual_sub_f32 v176, %[c0], v176\n" \
    "v_dual_fmac_f32 v56, v238, v187 :: v_dual_sub_f32 v177, %[c0], v177\n" \
    "s_wait_loadcnt 0x1\n" \
    "v_dual_mul_f32 v172, v172, v194 :: v_dual_mul_f32 v175, v194, v175\n" \
    "v_dual_mul_f32 v174, v174, v195 :: v_dual_mul_f32 v173, v195, v173\n" \
    "v_dual_mul_f32 v176, v176, v194 :: v_dual_mul_f32 v179, v194, v179\n" \
    "v_dual_mul_f32 v178, v178, v195 :: v_dual_mul_f32 v177, v195, v177\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[121:122], v[73:74], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[123:124], v[75:76], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[125:126], v[77:78], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[127:128], v[79:80], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[129:130], v[81:82], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[131:132], v[83:84], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[133:134], v[85:86], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[135:136], v[87:88], v[180:187] neg_lo:[0,1,0]\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v172, v170, v193 :: v_dual_lshlrev_b32 v183, 4, v183\n" \
    "v_dual_fmac_f32 v173, v171, v192 :: v_dual_lshlrev_b32 v182, 4, v182\n" \
    "v_dual_fmac_f32 v174, v199, v192 :: v_dual_lshlrev_b32 v181, 4, v181\n" \
    "v_dual_fmac_f32 v175, v198, v193 :: v_dual_lshlrev_b32 v180, 4, v180\n" \
    "v_dual_fmac_f32 v176, v202, v193 :: v_dual_lshlrev_b32 v187, 4, v187\n" \
    "v_dual_fmac_f32 v177, v203, v192 :: v_dual_lshlrev_b32 v186, 4, v186\n" \
    "v_dual_fmac_f32 v178, v207, v192 :: v_dual_lshlrev_b32 v185, 4, v185\n" \
    "v_dual_fmac_f32 v179, v206, v193 :: v_dual_lshlrev_b32 v184, 4, v184\n" \
    "s_barrier_wait -1\n" \
    "s_cmp_eq_u32 %[n], 1\n" \
    "s_cbranch_scc1 .Lglp_4_%=\n" \
    "s_barrier_signal -1\n" \
    ".Lglp_4_%=:\n" \
    "ds_load_b128 v[73:76], v220 offset:16384\n" \
    "ds_load_b128 v[77:80], v220 offset:16896\n" \
    "ds_load_b128 v[81:84], v220 offset:17408\n" \
    "ds_load_b128 v[85:88], v220 offset:17920\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[121:122], v[89:90], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[123:124], v[91:92], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[125:126], v[93:94], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[127:128], v[95:96], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[129:130], v[97:98], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[131:132], v[99:100], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[133:134], v[101:102], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[135:136], v[103:104], v[180:187] neg_lo:[0,0,0]\n" \
    "s_cmp_eq_u32 %[n], 1\n" \
    "s_cbranch_scc1 .Lglp_5_%=\n" \
    "global_load_b128 v[121:124], v220, %[w1] offset:128\n" \
    "global_load_b128 v[125:128], v220, %[w1] offset:640\n" \
    "global_load_b128 v[129:132], v220, %[w1] offset:1152\n" \
    "global_load_b128 v[133:136], v220, %[w1] offset:1664\n" \
    ".Lglp_5_%=:\n" \
    "ds_load_b128 v[89:92], v220 offset:18432\n" \
    "ds_load_b128 v[93:96], v220 offset:18944\n" \
    "ds_load_b128 v[97:100], v220 offset:19456\n" \
    "ds_load_b128 v[101:104], v220 offset:19968\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v25, v211, v172 :: v_dual_sub_f32 v182, %[c0], v182\n" \
    "v_dual_fmac_f32 v26, v0, v173 :: v_dual_sub_f32 v183, %[c0], v183\n" \
    "v_dual_fmac_f32 v27, v169, v174 :: v_dual_sub_f32 v180, %[c0], v180\n" \
    "v_dual_fmac_f32 v28, v210, v175 :: v_dual_sub_f32 v181, %[c0], v181\n" \
    "v_dual_fmac_f32 v29, v215, v176 :: v_dual_sub_f32 v186, %[c0], v186\n" \
    "v_dual_fmac_f32 v30, v196, v177 :: v_dual_sub_f32 v187, %[c0], v187\n" \
    "v_dual_fmac_f32 v31, v197, v178 :: v_dual_sub_f32 v184, %[c0], v184\n" \
    "v_dual_fmac_f32 v32, v214, v179 :: v_dual_sub_f32 v185, %[c0], v185\n" \
    "v_dual_mul_f32 v180, v180, v194 :: v_dual_mul_f32 v183, v194, v183\n" \
    "v_dual_mul_f32 v182, v182, v195 :: v_dual_mul_f32 v181, v195, v181\n" \
    "v_dual_mul_f32 v184, v184, v194 :: v_dual_mul_f32 v187, v194, v187\n" \
    "v_dual_mul_f32 v186, v186, v195 :: v_dual_mul_f32 v185, v195, v185\n" \
    "s_add_nc_u64 %[x1], %[x1], %[xstep]\n" \
    "s_add_nc_u64 %[s0], %[s0], %[sstep]\n" \
    "s_wait_alu depctr_sa_sdst(0)\n" \
    "v_permlane16_b32 v170, v209, 0x88888888, 0x88888888\n" \
    "v_permlane16_b32 v171, v209, 0x99999999, 0x99999999\n" \
    "v_permlane16_b32 v199, v209, 0xaaaaaaaa, 0xaaaaaaaa\n" \
    "v_permlane16_b32 v198, v209, 0xbbbbbbbb, 0xbbbbbbbb\n" \
    "v_permlane16_b32 v202, v209, 0xcccccccc, 0xcccccccc\n" \
    "v_permlane16_b32 v203, v209, 0xdddddddd, 0xdddddddd\n" \
    "v_permlane16_b32 v207, v209, 0xeeeeeeee, 0xeeeeeeee\n" \
    "v_permlane16_b32 v206, v209, 0xffffffff, 0xffffffff\n" \
    "v_permlane16_b32 v211, v208, 0x88888888, 0x88888888\n" \
    "v_permlane16_b32 v0, v208, 0x99999999, 0x99999999\n" \
    "v_permlane16_b32 v169, v208, 0xaaaaaaaa, 0xaaaaaaaa\n" \
    "v_permlane16_b32 v210, v208, 0xbbbbbbbb, 0xbbbbbbbb\n" \
    "v_permlane16_b32 v215, v208, 0xcccccccc, 0xcccccccc\n" \
    "v_permlane16_b32 v196, v208, 0xdddddddd, 0xdddddddd\n" \
    "v_permlane16_b32 v197, v208, 0xeeeeeeee, 0xeeeeeeee\n" \
    "v_permlane16_b32 v214, v208, 0xffffffff, 0xffffffff\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[137:138], v[73:74], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[139:140], v[75:76], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[141:142], v[77:78], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[143:144], v[79:80], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[145:146], v[81:82], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[147:148], v[83:84], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[149:150], v[85:86], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[151:152], v[87:88], v[172:179] neg_lo:[0,1,0]\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v180, v218, v193 :: v_dual_lshlrev_b32 v175, 4, v175\n" \
    "v_dual_fmac_f32 v181, v219, v192 :: v_dual_lshlrev_b32 v174, 4, v174\n" \
    "v_dual_fmac_f32 v182, v223, v192 :: v_dual_lshlrev_b32 v173, 4, v173\n" \
    "v_dual_fmac_f32 v183, v222, v193 :: v_dual_lshlrev_b32 v172, 4, v172\n" \
    "v_dual_fmac_f32 v184, v226, v193 :: v_dual_lshlrev_b32 v179, 4, v179\n" \
    "v_dual_fmac_f32 v185, v227, v192 :: v_dual_lshlrev_b32 v178, 4, v178\n" \
    "v_dual_fmac_f32 v186, v231, v192 :: v_dual_lshlrev_b32 v177, 4, v177\n" \
    "v_dual_fmac_f32 v187, v230, v193 :: v_dual_lshlrev_b32 v176, 4, v176\n" \
    "global_load_b128 v[192:195], v224, %[s1] offset:256\n" \
    "v_permlane16_b32 v218, v213, 0x88888888, 0x88888888\n" \
    "v_permlane16_b32 v219, v213, 0x99999999, 0x99999999\n" \
    "v_permlane16_b32 v223, v213, 0xaaaaaaaa, 0xaaaaaaaa\n" \
    "v_permlane16_b32 v222, v213, 0xbbbbbbbb, 0xbbbbbbbb\n" \
    "v_permlane16_b32 v226, v213, 0xcccccccc, 0xcccccccc\n" \
    "v_permlane16_b32 v227, v213, 0xdddddddd, 0xdddddddd\n" \
    "v_permlane16_b32 v231, v213, 0xeeeeeeee, 0xeeeeeeee\n" \
    "v_permlane16_b32 v230, v213, 0xffffffff, 0xffffffff\n" \
    "s_wait_dscnt 0x3\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[137:138], v[89:90], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[139:140], v[91:92], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x2\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[141:142], v[93:94], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[143:144], v[95:96], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x1\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[145:146], v[97:98], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[147:148], v[99:100], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x0\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[149:150], v[101:102], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[151:152], v[103:104], v[172:179] neg_lo:[0,0,0]\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v57, v235, v180 :: v_dual_sub_f32 v174, %[c0], v174\n" \
    "v_dual_fmac_f32 v58, v200, v181 :: v_dual_sub_f32 v175, %[c0], v175\n" \
    "v_dual_fmac_f32 v59, v201, v182 :: v_dual_sub_f32 v172, %[c0], v172\n" \
    "v_dual_fmac_f32 v60, v234, v183 :: v_dual_sub_f32 v173, %[c0], v173\n" \
    "v_dual_fmac_f32 v61, v239, v184 :: v_dual_sub_f32 v178, %[c0], v178\n" \
    "v_dual_fmac_f32 v62, v204, v185 :: v_dual_sub_f32 v179, %[c0], v179\n" \
    "v_dual_fmac_f32 v63, v205, v186 :: v_dual_sub_f32 v176, %[c0], v176\n" \
    "v_dual_fmac_f32 v64, v238, v187 :: v_dual_sub_f32 v177, %[c0], v177\n" \
    "v_permlane16_b32 v235, v212, 0x88888888, 0x88888888\n" \
    "v_permlane16_b32 v200, v212, 0x99999999, 0x99999999\n" \
    "v_permlane16_b32 v201, v212, 0xaaaaaaaa, 0xaaaaaaaa\n" \
    "v_permlane16_b32 v234, v212, 0xbbbbbbbb, 0xbbbbbbbb\n" \
    "v_permlane16_b32 v239, v212, 0xcccccccc, 0xcccccccc\n" \
    "v_permlane16_b32 v204, v212, 0xdddddddd, 0xdddddddd\n" \
    "v_permlane16_b32 v205, v212, 0xeeeeeeee, 0xeeeeeeee\n" \
    "v_permlane16_b32 v238, v212, 0xffffffff, 0xffffffff\n" \
    "s_wait_loadcnt 0x1\n" \
    "v_dual_mul_f32 v172, v172, v190 :: v_dual_mul_f32 v175, v190, v175\n" \
    "v_dual_mul_f32 v174, v174, v191 :: v_dual_mul_f32 v173, v191, v173\n" \
    "v_dual_mul_f32 v176, v176, v190 :: v_dual_mul_f32 v179, v190, v179\n" \
    "v_dual_mul_f32 v178, v178, v191 :: v_dual_mul_f32 v177, v191, v177\n" \
    "s_cmp_eq_u32 %[n], 1\n" \
    "s_cbranch_scc1 .Lglp_6_%=\n" \
    "s_barrier_wait -1\n" \
    "ds_store_b128 v221, v[65:68] offset:0\n" \
    "ds_store_b128 v221, v[69:72] offset:4096\n" \
    "global_load_b128 v[65:68], v221, %[x0] offset:8192\n" \
    "global_load_b128 v[69:72], v221, %[x0] offset:12288\n" \
    ".Lglp_6_%=:\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[153:154], v[73:74], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[155:156], v[75:76], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[157:158], v[77:78], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[159:160], v[79:80], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[161:162], v[81:82], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[163:164], v[83:84], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[165:166], v[85:86], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[167:168], v[87:88], v[180:187] neg_lo:[0,1,0]\n" \
    "ds_load_b128 v[73:76], v220 offset:20480\n" \
    "ds_load_b128 v[77:80], v220 offset:20992\n" \
    "ds_load_b128 v[81:84], v220 offset:21504\n" \
    "ds_load_b128 v[85:88], v220 offset:22016\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v172, v170, v189 :: v_dual_lshlrev_b32 v183, 4, v183\n" \
    "v_dual_fmac_f32 v173, v171, v188 :: v_dual_lshlrev_b32 v182, 4, v182\n" \
    "v_dual_fmac_f32 v174, v199, v188 :: v_dual_lshlrev_b32 v181, 4, v181\n" \
    "v_dual_fmac_f32 v175, v198, v189 :: v_dual_lshlrev_b32 v180, 4, v180\n" \
    "v_dual_fmac_f32 v176, v202, v189 :: v_dual_lshlrev_b32 v187, 4, v187\n" \
    "v_dual_fmac_f32 v177, v203, v188 :: v_dual_lshlrev_b32 v186, 4, v186\n" \
    "v_dual_fmac_f32 v178, v207, v188 :: v_dual_lshlrev_b32 v185, 4, v185\n" \
    "v_dual_fmac_f32 v179, v206, v189 :: v_dual_lshlrev_b32 v184, 4, v184\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[153:154], v[89:90], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[155:156], v[91:92], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[157:158], v[93:94], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[159:160], v[95:96], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[161:162], v[97:98], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[163:164], v[99:100], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[165:166], v[101:102], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[167:168], v[103:104], v[180:187] neg_lo:[0,0,0]\n" \
    "ds_load_b128 v[89:92], v220 offset:22528\n" \
    "ds_load_b128 v[93:96], v220 offset:23040\n" \
    "ds_load_b128 v[97:100], v220 offset:23552\n" \
    "ds_load_b128 v[101:104], v220 offset:24064\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v1, v211, v172 :: v_dual_sub_f32 v182, %[c0], v182\n" \
    "v_dual_fmac_f32 v2, v0, v173 :: v_dual_sub_f32 v183, %[c0], v183\n" \
    "v_dual_fmac_f32 v3, v169, v174 :: v_dual_sub_f32 v180, %[c0], v180\n" \
    "v_dual_fmac_f32 v4, v210, v175 :: v_dual_sub_f32 v181, %[c0], v181\n" \
    "v_dual_fmac_f32 v5, v215, v176 :: v_dual_sub_f32 v186, %[c0], v186\n" \
    "v_dual_fmac_f32 v6, v196, v177 :: v_dual_sub_f32 v187, %[c0], v187\n" \
    "v_dual_fmac_f32 v7, v197, v178 :: v_dual_sub_f32 v184, %[c0], v184\n" \
    "v_dual_fmac_f32 v8, v214, v179 :: v_dual_sub_f32 v185, %[c0], v185\n" \
    "v_dual_mul_f32 v180, v180, v190 :: v_dual_mul_f32 v183, v190, v183\n" \
    "v_dual_mul_f32 v182, v182, v191 :: v_dual_mul_f32 v181, v191, v181\n" \
    "v_dual_mul_f32 v184, v184, v190 :: v_dual_mul_f32 v187, v190, v187\n" \
    "v_dual_mul_f32 v186, v186, v191 :: v_dual_mul_f32 v185, v191, v185\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[137:138], v[73:74], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[139:140], v[75:76], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[141:142], v[77:78], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[143:144], v[79:80], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[145:146], v[81:82], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[147:148], v[83:84], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[149:150], v[85:86], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[151:152], v[87:88], v[172:179] neg_lo:[0,1,0]\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v180, v218, v189 :: v_dual_lshlrev_b32 v175, 4, v175\n" \
    "v_dual_fmac_f32 v181, v219, v188 :: v_dual_lshlrev_b32 v174, 4, v174\n" \
    "v_dual_fmac_f32 v182, v223, v188 :: v_dual_lshlrev_b32 v173, 4, v173\n" \
    "v_dual_fmac_f32 v183, v222, v189 :: v_dual_lshlrev_b32 v172, 4, v172\n" \
    "v_dual_fmac_f32 v184, v226, v189 :: v_dual_lshlrev_b32 v179, 4, v179\n" \
    "v_dual_fmac_f32 v185, v227, v188 :: v_dual_lshlrev_b32 v178, 4, v178\n" \
    "v_dual_fmac_f32 v186, v231, v188 :: v_dual_lshlrev_b32 v177, 4, v177\n" \
    "v_dual_fmac_f32 v187, v230, v189 :: v_dual_lshlrev_b32 v176, 4, v176\n" \
    "global_load_b128 v[188:191], v224, %[s1] offset:512\n" \
    "s_wait_dscnt 0x3\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[137:138], v[89:90], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[139:140], v[91:92], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x2\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[141:142], v[93:94], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[143:144], v[95:96], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x1\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[145:146], v[97:98], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[147:148], v[99:100], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x0\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[149:150], v[101:102], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[151:152], v[103:104], v[172:179] neg_lo:[0,0,0]\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v33, v235, v180 :: v_dual_sub_f32 v174, %[c0], v174\n" \
    "v_dual_fmac_f32 v34, v200, v181 :: v_dual_sub_f32 v175, %[c0], v175\n" \
    "v_dual_fmac_f32 v35, v201, v182 :: v_dual_sub_f32 v172, %[c0], v172\n" \
    "v_dual_fmac_f32 v36, v234, v183 :: v_dual_sub_f32 v173, %[c0], v173\n" \
    "v_dual_fmac_f32 v37, v239, v184 :: v_dual_sub_f32 v178, %[c0], v178\n" \
    "v_dual_fmac_f32 v38, v204, v185 :: v_dual_sub_f32 v179, %[c0], v179\n" \
    "v_dual_fmac_f32 v39, v205, v186 :: v_dual_sub_f32 v176, %[c0], v176\n" \
    "v_dual_fmac_f32 v40, v238, v187 :: v_dual_sub_f32 v177, %[c0], v177\n" \
    "s_wait_loadcnt 0x1\n" \
    "v_dual_mul_f32 v172, v172, v194 :: v_dual_mul_f32 v175, v194, v175\n" \
    "v_dual_mul_f32 v174, v174, v195 :: v_dual_mul_f32 v173, v195, v173\n" \
    "v_dual_mul_f32 v176, v176, v194 :: v_dual_mul_f32 v179, v194, v179\n" \
    "v_dual_mul_f32 v178, v178, v195 :: v_dual_mul_f32 v177, v195, v177\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[153:154], v[73:74], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[155:156], v[75:76], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[157:158], v[77:78], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[159:160], v[79:80], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[161:162], v[81:82], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[163:164], v[83:84], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[165:166], v[85:86], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[167:168], v[87:88], v[180:187] neg_lo:[0,1,0]\n" \
    "ds_load_b128 v[73:76], v220 offset:24576\n" \
    "ds_load_b128 v[77:80], v220 offset:25088\n" \
    "ds_load_b128 v[81:84], v220 offset:25600\n" \
    "ds_load_b128 v[85:88], v220 offset:26112\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v172, v170, v193 :: v_dual_lshlrev_b32 v183, 4, v183\n" \
    "v_dual_fmac_f32 v173, v171, v192 :: v_dual_lshlrev_b32 v182, 4, v182\n" \
    "v_dual_fmac_f32 v174, v199, v192 :: v_dual_lshlrev_b32 v181, 4, v181\n" \
    "v_dual_fmac_f32 v175, v198, v193 :: v_dual_lshlrev_b32 v180, 4, v180\n" \
    "v_dual_fmac_f32 v176, v202, v193 :: v_dual_lshlrev_b32 v187, 4, v187\n" \
    "v_dual_fmac_f32 v177, v203, v192 :: v_dual_lshlrev_b32 v186, 4, v186\n" \
    "v_dual_fmac_f32 v178, v207, v192 :: v_dual_lshlrev_b32 v185, 4, v185\n" \
    "v_dual_fmac_f32 v179, v206, v193 :: v_dual_lshlrev_b32 v184, 4, v184\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[153:154], v[89:90], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[155:156], v[91:92], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[157:158], v[93:94], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[159:160], v[95:96], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[161:162], v[97:98], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[163:164], v[99:100], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[165:166], v[101:102], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[167:168], v[103:104], v[180:187] neg_lo:[0,0,0]\n" \
    "ds_load_b128 v[89:92], v220 offset:26624\n" \
    "ds_load_b128 v[93:96], v220 offset:27136\n" \
    "ds_load_b128 v[97:100], v220 offset:27648\n" \
    "ds_load_b128 v[101:104], v220 offset:28160\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v9, v211, v172 :: v_dual_sub_f32 v182, %[c0], v182\n" \
    "v_dual_fmac_f32 v10, v0, v173 :: v_dual_sub_f32 v183, %[c0], v183\n" \
    "v_dual_fmac_f32 v11, v169, v174 :: v_dual_sub_f32 v180, %[c0], v180\n" \
    "v_dual_fmac_f32 v12, v210, v175 :: v_dual_sub_f32 v181, %[c0], v181\n" \
    "v_dual_fmac_f32 v13, v215, v176 :: v_dual_sub_f32 v186, %[c0], v186\n" \
    "v_dual_fmac_f32 v14, v196, v177 :: v_dual_sub_f32 v187, %[c0], v187\n" \
    "v_dual_fmac_f32 v15, v197, v178 :: v_dual_sub_f32 v184, %[c0], v184\n" \
    "v_dual_fmac_f32 v16, v214, v179 :: v_dual_sub_f32 v185, %[c0], v185\n" \
    "v_dual_mul_f32 v180, v180, v194 :: v_dual_mul_f32 v183, v194, v183\n" \
    "v_dual_mul_f32 v182, v182, v195 :: v_dual_mul_f32 v181, v195, v181\n" \
    "v_dual_mul_f32 v184, v184, v194 :: v_dual_mul_f32 v187, v194, v187\n" \
    "v_dual_mul_f32 v186, v186, v195 :: v_dual_mul_f32 v185, v195, v185\n" \
    "s_cmp_eq_u32 %[n], 1\n" \
    "s_cbranch_scc1 .Lglp_7_%=\n" \
    "ds_store_b128 v221, v[65:68] offset:8192\n" \
    "ds_store_b128 v221, v[69:72] offset:12288\n" \
    "global_load_b128 v[65:68], v221, %[x1] offset:0\n" \
    "global_load_b128 v[69:72], v221, %[x1] offset:4096\n" \
    ".Lglp_7_%=:\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[137:138], v[73:74], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[139:140], v[75:76], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[141:142], v[77:78], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[143:144], v[79:80], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[145:146], v[81:82], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[147:148], v[83:84], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[149:150], v[85:86], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[151:152], v[87:88], v[172:179] neg_lo:[0,1,0]\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v180, v218, v193 :: v_dual_lshlrev_b32 v175, 4, v175\n" \
    "v_dual_fmac_f32 v181, v219, v192 :: v_dual_lshlrev_b32 v174, 4, v174\n" \
    "v_dual_fmac_f32 v182, v223, v192 :: v_dual_lshlrev_b32 v173, 4, v173\n" \
    "v_dual_fmac_f32 v183, v222, v193 :: v_dual_lshlrev_b32 v172, 4, v172\n" \
    "v_dual_fmac_f32 v184, v226, v193 :: v_dual_lshlrev_b32 v179, 4, v179\n" \
    "v_dual_fmac_f32 v185, v227, v192 :: v_dual_lshlrev_b32 v178, 4, v178\n" \
    "v_dual_fmac_f32 v186, v231, v192 :: v_dual_lshlrev_b32 v177, 4, v177\n" \
    "v_dual_fmac_f32 v187, v230, v193 :: v_dual_lshlrev_b32 v176, 4, v176\n" \
    "global_load_b128 v[192:195], v224, %[s1] offset:768\n" \
    "s_wait_dscnt 0x3\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[137:138], v[89:90], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[139:140], v[91:92], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x2\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[141:142], v[93:94], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[143:144], v[95:96], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x1\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[145:146], v[97:98], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[147:148], v[99:100], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x0\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[149:150], v[101:102], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[151:152], v[103:104], v[172:179] neg_lo:[0,0,0]\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v41, v235, v180 :: v_dual_sub_f32 v174, %[c0], v174\n" \
    "v_dual_fmac_f32 v42, v200, v181 :: v_dual_sub_f32 v175, %[c0], v175\n" \
    "v_dual_fmac_f32 v43, v201, v182 :: v_dual_sub_f32 v172, %[c0], v172\n" \
    "v_dual_fmac_f32 v44, v234, v183 :: v_dual_sub_f32 v173, %[c0], v173\n" \
    "v_dual_fmac_f32 v45, v239, v184 :: v_dual_sub_f32 v178, %[c0], v178\n" \
    "v_dual_fmac_f32 v46, v204, v185 :: v_dual_sub_f32 v179, %[c0], v179\n" \
    "v_dual_fmac_f32 v47, v205, v186 :: v_dual_sub_f32 v176, %[c0], v176\n" \
    "v_dual_fmac_f32 v48, v238, v187 :: v_dual_sub_f32 v177, %[c0], v177\n" \
    "s_wait_loadcnt 0x1\n" \
    "v_dual_mul_f32 v172, v172, v190 :: v_dual_mul_f32 v175, v190, v175\n" \
    "v_dual_mul_f32 v174, v174, v191 :: v_dual_mul_f32 v173, v191, v173\n" \
    "v_dual_mul_f32 v176, v176, v190 :: v_dual_mul_f32 v179, v190, v179\n" \
    "v_dual_mul_f32 v178, v178, v191 :: v_dual_mul_f32 v177, v191, v177\n" \
    "s_cmp_eq_u32 %[n], 1\n" \
    "s_cbranch_scc1 .Lglp_8_%=\n" \
    "s_wait_dscnt 0x0\n" \
    "s_barrier_signal -1\n" \
    ".Lglp_8_%=:\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[153:154], v[73:74], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[155:156], v[75:76], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[157:158], v[77:78], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[159:160], v[79:80], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[161:162], v[81:82], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[163:164], v[83:84], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[165:166], v[85:86], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[167:168], v[87:88], v[180:187] neg_lo:[0,1,0]\n" \
    "ds_load_b128 v[73:76], v220 offset:28672\n" \
    "ds_load_b128 v[77:80], v220 offset:29184\n" \
    "ds_load_b128 v[81:84], v220 offset:29696\n" \
    "ds_load_b128 v[85:88], v220 offset:30208\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v172, v170, v189 :: v_dual_lshlrev_b32 v183, 4, v183\n" \
    "v_dual_fmac_f32 v173, v171, v188 :: v_dual_lshlrev_b32 v182, 4, v182\n" \
    "v_dual_fmac_f32 v174, v199, v188 :: v_dual_lshlrev_b32 v181, 4, v181\n" \
    "v_dual_fmac_f32 v175, v198, v189 :: v_dual_lshlrev_b32 v180, 4, v180\n" \
    "v_dual_fmac_f32 v176, v202, v189 :: v_dual_lshlrev_b32 v187, 4, v187\n" \
    "v_dual_fmac_f32 v177, v203, v188 :: v_dual_lshlrev_b32 v186, 4, v186\n" \
    "v_dual_fmac_f32 v178, v207, v188 :: v_dual_lshlrev_b32 v185, 4, v185\n" \
    "v_dual_fmac_f32 v179, v206, v189 :: v_dual_lshlrev_b32 v184, 4, v184\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[153:154], v[89:90], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[155:156], v[91:92], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[157:158], v[93:94], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[159:160], v[95:96], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[161:162], v[97:98], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[163:164], v[99:100], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[165:166], v[101:102], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[167:168], v[103:104], v[180:187] neg_lo:[0,0,0]\n" \
    "ds_load_b128 v[89:92], v220 offset:30720\n" \
    "ds_load_b128 v[93:96], v220 offset:31232\n" \
    "ds_load_b128 v[97:100], v220 offset:31744\n" \
    "ds_load_b128 v[101:104], v220 offset:32256\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v17, v211, v172 :: v_dual_sub_f32 v182, %[c0], v182\n" \
    "v_dual_fmac_f32 v18, v0, v173 :: v_dual_sub_f32 v183, %[c0], v183\n" \
    "v_dual_fmac_f32 v19, v169, v174 :: v_dual_sub_f32 v180, %[c0], v180\n" \
    "v_dual_fmac_f32 v20, v210, v175 :: v_dual_sub_f32 v181, %[c0], v181\n" \
    "v_dual_fmac_f32 v21, v215, v176 :: v_dual_sub_f32 v186, %[c0], v186\n" \
    "v_dual_fmac_f32 v22, v196, v177 :: v_dual_sub_f32 v187, %[c0], v187\n" \
    "v_dual_fmac_f32 v23, v197, v178 :: v_dual_sub_f32 v184, %[c0], v184\n" \
    "v_dual_fmac_f32 v24, v214, v179 :: v_dual_sub_f32 v185, %[c0], v185\n" \
    "v_dual_mul_f32 v180, v180, v190 :: v_dual_mul_f32 v183, v190, v183\n" \
    "v_dual_mul_f32 v182, v182, v191 :: v_dual_mul_f32 v181, v191, v181\n" \
    "v_dual_mul_f32 v184, v184, v190 :: v_dual_mul_f32 v187, v190, v187\n" \
    "v_dual_mul_f32 v186, v186, v191 :: v_dual_mul_f32 v185, v191, v185\n" \
    "s_wait_dscnt 0x7\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[137:138], v[73:74], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[139:140], v[75:76], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x6\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[141:142], v[77:78], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[143:144], v[79:80], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x5\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[145:146], v[81:82], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[147:148], v[83:84], v[172:179] neg_lo:[0,1,0]\n" \
    "s_wait_dscnt 0x4\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[149:150], v[85:86], v[172:179] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[151:152], v[87:88], v[172:179] neg_lo:[0,1,0]\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v180, v218, v189 :: v_dual_lshlrev_b32 v175, 4, v175\n" \
    "v_dual_fmac_f32 v181, v219, v188 :: v_dual_lshlrev_b32 v174, 4, v174\n" \
    "v_dual_fmac_f32 v182, v223, v188 :: v_dual_lshlrev_b32 v173, 4, v173\n" \
    "v_dual_fmac_f32 v183, v222, v189 :: v_dual_lshlrev_b32 v172, 4, v172\n" \
    "v_dual_fmac_f32 v184, v226, v189 :: v_dual_lshlrev_b32 v179, 4, v179\n" \
    "v_dual_fmac_f32 v185, v227, v188 :: v_dual_lshlrev_b32 v178, 4, v178\n" \
    "v_dual_fmac_f32 v186, v231, v188 :: v_dual_lshlrev_b32 v177, 4, v177\n" \
    "v_dual_fmac_f32 v187, v230, v189 :: v_dual_lshlrev_b32 v176, 4, v176\n" \
    "s_cmp_eq_u32 %[n], 1\n" \
    "s_cbranch_scc1 .Lglp_9_%=\n" \
    "global_load_b128 v[188:191], v224, %[s0] offset:0\n" \
    ".Lglp_9_%=:\n" \
    "s_wait_dscnt 0x3\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[137:138], v[89:90], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[139:140], v[91:92], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x2\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[141:142], v[93:94], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[143:144], v[95:96], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x1\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[145:146], v[97:98], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[147:148], v[99:100], v[172:179] neg_lo:[0,0,0]\n" \
    "s_wait_dscnt 0x0\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[149:150], v[101:102], v[172:179] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[172:179], v[151:152], v[103:104], v[172:179] neg_lo:[0,0,0]\n" \
    "s_cmp_eq_u32 %[n], 1\n" \
    "s_cbranch_scc1 .Lglp_10_%=\n" \
    "global_load_b128 v[137:140], v220, %[w0] offset:2176\n" \
    "global_load_b128 v[141:144], v220, %[w0] offset:2688\n" \
    "global_load_b128 v[145:148], v220, %[w0] offset:3200\n" \
    "global_load_b128 v[149:152], v220, %[w0] offset:3712\n" \
    ".Lglp_10_%=:\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v49, v235, v180 :: v_dual_sub_f32 v174, %[c0], v174\n" \
    "v_dual_fmac_f32 v50, v200, v181 :: v_dual_sub_f32 v175, %[c0], v175\n" \
    "v_dual_fmac_f32 v51, v201, v182 :: v_dual_sub_f32 v172, %[c0], v172\n" \
    "v_dual_fmac_f32 v52, v234, v183 :: v_dual_sub_f32 v173, %[c0], v173\n" \
    "v_dual_fmac_f32 v53, v239, v184 :: v_dual_sub_f32 v178, %[c0], v178\n" \
    "v_dual_fmac_f32 v54, v204, v185 :: v_dual_sub_f32 v179, %[c0], v179\n" \
    "v_dual_fmac_f32 v55, v205, v186 :: v_dual_sub_f32 v176, %[c0], v176\n" \
    "v_dual_fmac_f32 v56, v238, v187 :: v_dual_sub_f32 v177, %[c0], v177\n" \
    "s_wait_loadcnt 0x0\n" \
    "v_dual_mul_f32 v172, v172, v194 :: v_dual_mul_f32 v175, v194, v175\n" \
    "v_dual_mul_f32 v174, v174, v195 :: v_dual_mul_f32 v173, v195, v173\n" \
    "v_dual_mul_f32 v176, v176, v194 :: v_dual_mul_f32 v179, v194, v179\n" \
    "v_dual_mul_f32 v178, v178, v195 :: v_dual_mul_f32 v177, v195, v177\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[153:154], v[73:74], 0.15915494 neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[155:156], v[75:76], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[157:158], v[77:78], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[159:160], v[79:80], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[161:162], v[81:82], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[163:164], v[83:84], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[165:166], v[85:86], v[180:187] neg_lo:[0,1,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[167:168], v[87:88], v[180:187] neg_lo:[0,1,0]\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v172, v170, v193 :: v_dual_lshlrev_b32 v183, 4, v183\n" \
    "v_dual_fmac_f32 v173, v171, v192 :: v_dual_lshlrev_b32 v182, 4, v182\n" \
    "v_dual_fmac_f32 v174, v199, v192 :: v_dual_lshlrev_b32 v181, 4, v181\n" \
    "v_dual_fmac_f32 v175, v198, v193 :: v_dual_lshlrev_b32 v180, 4, v180\n" \
    "v_dual_fmac_f32 v176, v202, v193 :: v_dual_lshlrev_b32 v187, 4, v187\n" \
    "v_dual_fmac_f32 v177, v203, v192 :: v_dual_lshlrev_b32 v186, 4, v186\n" \
    "v_dual_fmac_f32 v178, v207, v192 :: v_dual_lshlrev_b32 v185, 4, v185\n" \
    "v_dual_fmac_f32 v179, v206, v193 :: v_dual_lshlrev_b32 v184, 4, v184\n" \
    "s_cmp_eq_u32 %[n], 1\n" \
    "s_cbranch_scc1 .Lglp_11_%=\n" \
    "s_barrier_wait -1\n" \
    "s_barrier_signal -1\n" \
    "ds_load_b128 v[73:76], v220 offset:0\n" \
    "ds_load_b128 v[77:80], v220 offset:512\n" \
    "ds_load_b128 v[81:84], v220 offset:1024\n" \
    "ds_load_b128 v[85:88], v220 offset:1536\n" \
    ".Lglp_11_%=:\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[153:154], v[89:90], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[155:156], v[91:92], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[157:158], v[93:94], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[159:160], v[95:96], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[161:162], v[97:98], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[163:164], v[99:100], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[165:166], v[101:102], v[180:187] neg_lo:[0,0,0]\n" \
    "v_wmma_i32_16x16x32_iu4 v[180:187], v[167:168], v[103:104], v[180:187] neg_lo:[0,0,0]\n" \
    "s_cmp_eq_u32 %[n], 1\n" \
    "s_cbranch_scc1 .Lglp_12_%=\n" \
    "global_load_b128 v[153:156], v220, %[w1] offset:2176\n" \
    "global_load_b128 v[157:160], v220, %[w1] offset:2688\n" \
    "global_load_b128 v[161:164], v220, %[w1] offset:3200\n" \
    "global_load_b128 v[165:168], v220, %[w1] offset:3712\n" \
    "ds_load_b128 v[89:92], v220 offset:2048\n" \
    "ds_load_b128 v[93:96], v220 offset:2560\n" \
    "ds_load_b128 v[97:100], v220 offset:3072\n" \
    "ds_load_b128 v[101:104], v220 offset:3584\n" \
    ".Lglp_12_%=:\n" \
    "s_delay_alu instid0(VALU_DEP_1)\n" \
    "v_dual_fmac_f32 v25, v211, v172 :: v_dual_sub_f32 v182, %[c0], v182\n" \
    "v_dual_fmac_f32 v26, v0, v173 :: v_dual_sub_f32 v183, %[c0], v183\n" \
    "v_dual_fmac_f32 v27, v169, v174 :: v_dual_sub_f32 v180, %[c0], v180\n" \
    "v_dual_fmac_f32 v28, v210, v175 :: v_dual_sub_f32 v181, %[c0], v181\n" \
    "v_dual_fmac_f32 v29, v215, v176 :: v_dual_sub_f32 v186, %[c0], v186\n" \
    "v_dual_fmac_f32 v30, v196, v177 :: v_dual_sub_f32 v187, %[c0], v187\n" \
    "v_dual_fmac_f32 v31, v197, v178 :: v_dual_sub_f32 v184, %[c0], v184\n" \
    "v_dual_fmac_f32 v32, v214, v179 :: v_dual_sub_f32 v185, %[c0], v185\n" \
    "v_dual_mul_f32 v180, v180, v194 :: v_dual_mul_f32 v183, v194, v183\n" \
    "v_dual_mul_f32 v182, v182, v195 :: v_dual_mul_f32 v181, v195, v181\n" \
    "v_dual_mul_f32 v184, v184, v194 :: v_dual_mul_f32 v187, v194, v187\n" \
    "v_dual_mul_f32 v186, v186, v195 :: v_dual_mul_f32 v185, v195, v185\n" \
    "s_add_nc_u64 %[x0], %[x0], %[xstep]\n" \
    "s_add_nc_u64 %[s1], %[s1], %[sstep]\n" \
    "s_add_nc_u64 %[w0], %[w0], 4224\n" \
    "s_add_nc_u64 %[w1], %[w1], 4224\n" \
    "s_sub_co_i32 %[n], %[n], 1\n" \
    "s_wait_alu depctr_sa_sdst(0)\n" \
    "s_cmp_lg_u32 %[n], 0\n" \
    "s_cbranch_scc1 .Lglp_next_%=\n" \
    "v_fmac_f32_e32 v180, v218, v193\n" \
    "v_fmac_f32_e32 v181, v219, v192\n" \
    "v_fmac_f32_e32 v182, v223, v192\n" \
    "v_fmac_f32_e32 v183, v222, v193\n" \
    "v_fmac_f32_e32 v184, v226, v193\n" \
    "v_fmac_f32_e32 v185, v227, v192\n" \
    "v_fmac_f32_e32 v186, v231, v192\n" \
    "v_fmac_f32_e32 v187, v230, v193\n" \
    "v_fmac_f32_e32 v57, v235, v180\n" \
    "v_fmac_f32_e32 v58, v200, v181\n" \
    "v_fmac_f32_e32 v59, v201, v182\n" \
    "v_fmac_f32_e32 v60, v234, v183\n" \
    "v_fmac_f32_e32 v61, v239, v184\n" \
    "v_fmac_f32_e32 v62, v204, v185\n" \
    "v_fmac_f32_e32 v63, v205, v186\n" \
    "v_fmac_f32_e32 v64, v238, v187\n"
#else
#define GLIMMER_LOOP_2 ""
#endif
