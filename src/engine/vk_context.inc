// vk_context.inc — Vulkan 1.2 device init, VRAM/host-pinned buffers, pipelines, and GPU probe
    // [v1.2-platform] Query host MemAvailable for unified-memory iGPU pool safety clamping.
    static uint64_t query_host_available_ram() {
#ifdef _WIN32
        MEMORYSTATUSEX ms{}; ms.dwLength = sizeof(ms);
        return GlobalMemoryStatusEx(&ms) ? (uint64_t)ms.ullAvailPhys : 0ULL;
#else
        FILE* f = std::fopen("/proc/meminfo", "r");
        if (!f) return 0ULL;
        char line[256];
        uint64_t avail_kb = 0;
        while (std::fgets(line, sizeof(line), f)) {
            if (std::sscanf(line, "MemAvailable: %llu kB", (unsigned long long*)&avail_kb) == 1) break;
        }
        std::fclose(f);
        return avail_kb * 1024ULL;
#endif
    }

    uint64_t calc_igpu_safe_budget(uint64_t raw_avail) const {
        if (!is_igpu) return raw_avail;
        uint64_t pool_avail = raw_avail;
        if (host_avail_bytes > 0) pool_avail = std::min(pool_avail, host_avail_bytes);
        if (pool_avail > igpu_reserve_bytes) return pool_avail - igpu_reserve_bytes;
        return pool_avail / 2ULL;
    }

    void query_vram_budget(uint64_t& out_raw, uint64_t& out_avail) {
        out_raw = 0; out_avail = 0;
        VkPhysicalDeviceMemoryBudgetPropertiesEXT mbp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
        if (has_memory_budget) mp2.pNext = &mbp;
        vkGetPhysicalDeviceMemoryProperties2(phys, &mp2);
        mem_props = mp2.memoryProperties;
        uint32_t best_heap = UINT32_MAX;
        for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i) {
            if ((mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
                mem_props.memoryHeaps[i].size > out_raw) {
                out_raw = mem_props.memoryHeaps[i].size;
                best_heap = i;
            }
        }
        if (has_memory_budget && best_heap != UINT32_MAX) {
            uint64_t b = mbp.heapBudget[best_heap];
            uint64_t u = mbp.heapUsage[best_heap];
            out_avail = (b > u) ? (b - u) : 0ULL;
            if (out_avail > out_raw) out_avail = out_raw;
        } else {
            out_avail = out_raw;
        }
    }

    bool init_vulkan() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "orochi"; app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
        ORO_VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t nd = 0; ORO_VK_CHECK(vkEnumeratePhysicalDevices(instance, &nd, nullptr));
        if (nd == 0) { fprintf(stderr, "[OROCHI ERR] No Vulkan GPU found!\n"); return false; }
        std::vector<VkPhysicalDevice> devs(nd); ORO_VK_CHECK(vkEnumeratePhysicalDevices(instance, &nd, devs.data()));
        uint32_t sel_idx = 0;
        if (requested_gpu_idx >= 0) {
            if ((uint32_t)requested_gpu_idx >= nd) {
                fprintf(stderr, "[OROCHI ERR] --gpu %d out of range (found %u Vulkan devices):\n", requested_gpu_idx, nd);
                for (uint32_t i = 0; i < nd; ++i) {
                    VkPhysicalDeviceProperties pr{}; vkGetPhysicalDeviceProperties(devs[i], &pr);
                    fprintf(stderr, "  [%u] %s (type=%d)\n", i, pr.deviceName, (int)pr.deviceType);
                }
                return false;
            }
            sel_idx = (uint32_t)requested_gpu_idx;
        } else {
            for (uint32_t i = 0; i < nd; ++i) {
                VkPhysicalDeviceProperties pr{}; vkGetPhysicalDeviceProperties(devs[i], &pr);
                if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { sel_idx = i; break; }
            }
        }
        phys = devs[sel_idx];

        // Enumerate device extensions for VK_EXT_subgroup_size_control & VK_EXT_memory_budget
        uint32_t ext_cnt = 0;
        ORO_VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_cnt, nullptr));
        std::vector<VkExtensionProperties> exts(ext_cnt);
        if (ext_cnt > 0) ORO_VK_CHECK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_cnt, exts.data()));
        auto has_ext = [&](const char* name) {
            for (const auto& e : exts) if (std::strcmp(e.extensionName, name) == 0) return true;
            return false;
        };
        has_subgroup_size_control = has_ext(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
        has_memory_budget         = has_ext(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        has_ext_idp               = has_ext(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);

        // Query properties, subgroup size control, maintenance3 limits, and integer dot product
        VkPhysicalDeviceSubgroupProperties sg_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceMaintenance3Properties m3_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
        VkPhysicalDeviceSubgroupSizeControlPropertiesEXT ssc_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT};
        VkPhysicalDeviceShaderIntegerDotProductPropertiesKHR idp_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES_KHR};
        VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        sg_props.pNext = &m3_props;
        void** p_tail = &m3_props.pNext;
        if (has_subgroup_size_control) { *p_tail = &ssc_props; p_tail = &ssc_props.pNext; }
        if (has_ext_idp)               { *p_tail = &idp_props; p_tail = &idp_props.pNext; }
        props2.pNext = &sg_props;
        vkGetPhysicalDeviceProperties2(phys, &props2);

        const VkPhysicalDeviceProperties& props = props2.properties;
        gpu_name = props.deviceName;
        default_subgroup_size = sg_props.subgroupSize;
        max_storage_buffer_range = (uint64_t)props.limits.maxStorageBufferRange;
        max_memory_alloc_size    = (uint64_t)m3_props.maxMemoryAllocationSize;
        max_buffer_size          = std::min(max_storage_buffer_range, max_memory_alloc_size > 0 ? max_memory_alloc_size : max_storage_buffer_range);

        VkPhysicalDeviceShaderFloat16Int8Features f16_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT ssc_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
        VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR idp_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR};
        VkPhysicalDeviceFeatures2 feat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        feat2.pNext = &f16_feat;
        void** f_tail = &f16_feat.pNext;
        if (has_subgroup_size_control) { *f_tail = &ssc_feat; f_tail = &ssc_feat.pNext; }
        if (has_ext_idp)               { *f_tail = &idp_feat; f_tail = &idp_feat.pNext; }
        vkGetPhysicalDeviceFeatures2(phys, &feat2);
        has_shader_f16 = (f16_feat.shaderFloat16 == VK_TRUE);
        has_int_dot_4x8_signed = has_ext_idp &&
                                 (idp_feat.shaderIntegerDotProduct == VK_TRUE) &&
                                 (idp_props.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE);
        if (has_subgroup_size_control) {
            min_subgroup_size   = ssc_props.minSubgroupSize;
            max_subgroup_size   = ssc_props.maxSubgroupSize;
            max_wg_subgroups    = ssc_props.maxComputeWorkgroupSubgroups;
            req_subgroup_stages = ssc_props.requiredSubgroupSizeStages;
            can_force_wave32 = (ssc_feat.subgroupSizeControl == VK_TRUE) &&
                               (min_subgroup_size <= 32u && max_subgroup_size >= 32u) &&
                               ((req_subgroup_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0) &&
                               (max_wg_subgroups >= 8u);
            has_compute_full_subgroups = can_force_wave32 && (ssc_feat.computeFullSubgroups == VK_TRUE);
        } else {
            min_subgroup_size = default_subgroup_size;
            max_subgroup_size = default_subgroup_size;
            max_wg_subgroups  = 0u;
            req_subgroup_stages = 0u;
            can_force_wave32 = false;
            has_compute_full_subgroups = false;
        }
        if (!can_force_wave32 && default_subgroup_size != 32u) {
            fprintf(stderr,
                    "[OROCHI ERR] GPU [%u] '%s' defaults to subgroupSize=%u and cannot satisfy required Wave32 "
                    "(ext=%d, min=%u, max=%u, maxWgSg=%u, stages=0x%x). Refusing silent Wave64 corruption!\n",
                    sel_idx, gpu_name.c_str(), default_subgroup_size,
                    (int)has_subgroup_size_control, min_subgroup_size, max_subgroup_size,
                    max_wg_subgroups, (unsigned)req_subgroup_stages);
            return false;
        }

        query_vram_budget(raw_vram_bytes, avail_vram_bytes);
        total_vram_bytes = avail_vram_bytes;
        is_igpu = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU); // [v1.2-platform]
        host_avail_bytes = query_host_available_ram();
        if (is_igpu) {
            if (const char* res_env = std::getenv("OROCHI_IGPU_RESERVE_MB")) {
                igpu_reserve_bytes = (uint64_t)std::max(0, std::atoi(res_env)) * 1048576ULL;
            } else if (raw_vram_bytes >= (8ULL << 30)) {
                igpu_reserve_bytes = 2048ULL * 1048576ULL; // desktop compositor + OS headroom
            } else if (raw_vram_bytes >= (6ULL << 30)) {
                igpu_reserve_bytes = 1536ULL * 1048576ULL;
            } else {
                igpu_reserve_bytes = raw_vram_bytes / 4ULL;
            }
        } else {
            igpu_reserve_bytes = 0ULL;
        }
        has_rebar = false;
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            VkMemoryPropertyFlags pf = mem_props.memoryTypes[i].propertyFlags;
            if ((pf & (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) ==
                (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
                uint32_t hi = mem_props.memoryTypes[i].heapIndex;
                if (hi < mem_props.memoryHeapCount && mem_props.memoryHeaps[hi].size > (512ULL << 20))
                    has_rebar = true;
            }
        }

        uint32_t qc = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &qc, nullptr);
        std::vector<VkQueueFamilyProperties> qp(qc); vkGetPhysicalDeviceQueueFamilyProperties(phys, &qc, qp.data());
        // [v2.3.3] Explicitly prefer universal graphics+compute queue (avoids async-compute penalty
        // documented in llama.cpp PR #20599 / commit 740a447); opt-in OROCHI_COMPUTE_QUEUE=1 overrides.
        const bool want_compute_only = (std::getenv("OROCHI_COMPUTE_QUEUE") != nullptr &&
                                        std::atoi(std::getenv("OROCHI_COMPUTE_QUEUE")) != 0);
        uint32_t q_gfx_comp = UINT32_MAX, q_comp_only = UINT32_MAX, q_any_comp = UINT32_MAX;
        for (uint32_t i = 0; i < qc; ++i) {
            if (!(qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
            if (q_any_comp == UINT32_MAX) q_any_comp = i;
            if (qp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
                if (q_gfx_comp == UINT32_MAX) q_gfx_comp = i;
            } else if (q_comp_only == UINT32_MAX) {
                q_comp_only = i;
            }
        }
        if (want_compute_only && q_comp_only != UINT32_MAX) qfamily = q_comp_only;
        else if (q_gfx_comp != UINT32_MAX) qfamily = q_gfx_comp;
        else if (q_any_comp != UINT32_MAX) qfamily = q_any_comp;
        else { fprintf(stderr, "[OROCHI ERR] No Vulkan compute queue family found!\n"); return false; }
        float prio = 1.0f;
        VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        dqci.queueFamilyIndex = qfamily; dqci.queueCount = 1; dqci.pQueuePriorities = &prio;

        std::vector<const char*> enable_exts;
        if (can_force_wave32) enable_exts.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
        if (has_memory_budget) enable_exts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        if (has_int_dot_4x8_signed) enable_exts.push_back(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);

        VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR idp_enable{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR};
        idp_enable.shaderIntegerDotProduct = has_int_dot_4x8_signed ? VK_TRUE : VK_FALSE;

        VkPhysicalDeviceShaderFloat16Int8Features f16_enable{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        f16_enable.pNext         = has_int_dot_4x8_signed ? (void*)&idp_enable : nullptr;
        f16_enable.shaderFloat16 = has_shader_f16 ? VK_TRUE : VK_FALSE;
        f16_enable.shaderInt8    = VK_FALSE;

        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT ssc_enable{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
        ssc_enable.pNext = has_shader_f16 ? (void*)&f16_enable : (has_int_dot_4x8_signed ? (void*)&idp_enable : nullptr);
        ssc_enable.subgroupSizeControl  = can_force_wave32 ? VK_TRUE : VK_FALSE;
        ssc_enable.computeFullSubgroups = has_compute_full_subgroups ? VK_TRUE : VK_FALSE;

        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = can_force_wave32 ? (void*)&ssc_enable
                  : (has_shader_f16 ? (void*)&f16_enable
                  : (has_int_dot_4x8_signed ? (void*)&idp_enable : nullptr));
        dci.pEnabledFeatures = nullptr;
        dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &dqci;
        dci.enabledExtensionCount = (uint32_t)enable_exts.size();
        dci.ppEnabledExtensionNames = enable_exts.empty() ? nullptr : enable_exts.data();
        ORO_VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, qfamily, 0, &queue);
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = qfamily; cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        ORO_VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &cmd_pool));
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cmd_pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
        ORO_VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; ORO_VK_CHECK(vkCreateFence(dev, &fci, nullptr, &sync_fence));
        init_pipeline_cache(props);

        const char* dtype = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? "dGPU"
                          : (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? "iGPU" : "GPU";
        printf("[OROCHI VK] [%u/%u] %s (%s) | API %u.%u.%u | VRAM %.2f/%.2f GiB %s | ReBAR=%s | f16=%s | idp=%s | sg=%u (%u-%u) Wave32=%s%s | maxSSBO=%llu MiB\n",
               sel_idx, nd, gpu_name.c_str(), dtype,
               VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion),
               (double)avail_vram_bytes / 1073741824.0, (double)raw_vram_bytes / 1073741824.0,
               has_memory_budget ? "avail" : "raw",
               has_rebar ? "ON" : "OFF",
               has_shader_f16 ? "ON" : "OFF",
               has_int_dot_4x8_signed ? "ON" : "OFF",
               default_subgroup_size, min_subgroup_size, max_subgroup_size,
               can_force_wave32 ? "forced" : (default_subgroup_size == 32u ? "native" : "NO"),
               has_compute_full_subgroups ? "+full" : "",
               (unsigned long long)(max_storage_buffer_range >> 20));
        if (is_igpu) {
            uint64_t safe_b = calc_igpu_safe_budget(avail_vram_bytes);
            printf("[OROCHI iGPU UMA] Direct-upload=%s | HostAvail=%.2f GiB | Reserve=%.2f GiB | SafeBudget=%.2f GiB\n",
                   (has_rebar && !std::getenv("OROCHI_IGPU_NO_DIRECT")) ? "ON" : "OFF",
                   (double)host_avail_bytes / 1073741824.0,
                   (double)igpu_reserve_bytes / 1073741824.0,
                   (double)safe_b / 1073741824.0);
        }
        fflush(stdout);
        return true;
    }

    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags req) {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & req) == req)) return i;
        fprintf(stderr, "[OROCHI ERR] No Vulkan mem type for 0x%x\n", req); std::exit(1);
    }

    VkBuf make_buf(VkDeviceSize sz, VkBufferUsageFlags u, VkMemoryPropertyFlags f) {
        VkBuf b{}; b.size = sz;
        b.is_device_local = (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz; bci.usage = u; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ORO_VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &b.buf));
        VkMemoryRequirements req{}; vkGetBufferMemoryRequirements(dev, b.buf, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size; mai.memoryTypeIndex = find_mem(req.memoryTypeBits, f);
        ORO_VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &b.mem));
        ORO_VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
        b.alloc_size = req.size;
        if (b.is_device_local) vram_used_gib += (double)req.size / 1073741824.0;
        if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ORO_VK_CHECK(vkMapMemory(dev, b.mem, 0, sz, 0, &b.mapped));
        return b;
    }

    // Allocate pinned System RAM (HOST_VISIBLE | HOST_COHERENT, NEVER touching 256MB PCIe BAR DEVICE_LOCAL!)
    VkBuf make_host_pinned_buf(VkDeviceSize sz, VkBufferUsageFlags u) {
        VkBuf b{}; b.size = sz; b.is_device_local = false;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz; bci.usage = u; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ORO_VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &b.buf));
        VkMemoryRequirements req{}; vkGetBufferMemoryRequirements(dev, b.buf, &req);
        VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t mt = UINT32_MAX;
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) &&
                ((mem_props.memoryTypes[i].propertyFlags & want) == want) &&
                ((mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0)) {
                mt = i; break;
            }
        }
        if (mt == UINT32_MAX) mt = find_mem(req.memoryTypeBits, want);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size; mai.memoryTypeIndex = mt;
        ORO_VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &b.mem));
        ORO_VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
        b.alloc_size = req.size;
        b.is_device_local = (mem_props.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        if (b.is_device_local) vram_used_gib += (double)req.size / 1073741824.0;
        ORO_VK_CHECK(vkMapMemory(dev, b.mem, 0, sz, 0, &b.mapped));
        return b;
    }

    // Allocate CPU-CACHED pinned System RAM (HOST_VISIBLE | HOST_COHERENT | HOST_CACHED)
    // Critical for fast GPU->CPU readbacks (avoids 50 MB/s uncached Write-Combining reads!).
    VkBuf make_host_cached_buf(VkDeviceSize sz, VkBufferUsageFlags u) {
        VkBuf b{}; b.size = sz; b.is_device_local = false;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sz; bci.usage = u; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ORO_VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &b.buf));
        VkMemoryRequirements req{}; vkGetBufferMemoryRequirements(dev, b.buf, &req);
        VkMemoryPropertyFlags want_cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        VkMemoryPropertyFlags want_fb     = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t mt = UINT32_MAX;
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) &&
                ((mem_props.memoryTypes[i].propertyFlags & want_cached) == want_cached) &&
                ((mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0)) {
                mt = i; break;
            }
        }
        if (mt == UINT32_MAX) mt = find_mem(req.memoryTypeBits, want_fb);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size; mai.memoryTypeIndex = mt;
        ORO_VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &b.mem));
        ORO_VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
        b.alloc_size = req.size;
        b.is_device_local = (mem_props.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        if (b.is_device_local) vram_used_gib += (double)req.size / 1073741824.0;
        ORO_VK_CHECK(vkMapMemory(dev, b.mem, 0, sz, 0, &b.mapped));
        return b;
    }

    void free_buf(VkBuf& b) {
        if (b.mapped) { vkUnmapMemory(dev, b.mem); b.mapped = nullptr; }
        if (b.buf) { vkDestroyBuffer(dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
        if (b.mem) {
            if (b.is_device_local) vram_used_gib -= (double)(b.alloc_size ? b.alloc_size : b.size) / 1073741824.0;
            vkFreeMemory(dev, b.mem, nullptr); b.mem = VK_NULL_HANDLE;
        }
        b.size = 0;
        b.alloc_size = 0;
    }

    void free_pipe(VkPipe& p) {
        if (p.pipe)   { vkDestroyPipeline(dev, p.pipe, nullptr); p.pipe = VK_NULL_HANDLE; }
        if (p.layout) { vkDestroyPipelineLayout(dev, p.layout, nullptr); p.layout = VK_NULL_HANDLE; }
        if (p.dpool)  { vkDestroyDescriptorPool(dev, p.dpool, nullptr); p.dpool = VK_NULL_HANDLE; }
        if (p.dsl)    { vkDestroyDescriptorSetLayout(dev, p.dsl, nullptr); p.dsl = VK_NULL_HANDLE; }
    }

    // [v1.2-platform] Weight buffer allocator: on unified-memory iGPU (RADV PHOENIX / Strix Halo),
    // use DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT when available so upload_chunked() writes directly
    // via memcpy without a redundant 64 MiB staging buffer or DRAM->DRAM vkCmdCopyBuffer.
    // On dGPU, allocates pure DEVICE_LOCAL_BIT unchanged.
    VkBuf make_weight_buf(VkDeviceSize sz, VkBufferUsageFlags u) {
        if (is_igpu && has_rebar && !std::getenv("OROCHI_IGPU_NO_DIRECT")) {
            VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                                       | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                                       | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            VkBuf b{}; b.size = sz; b.is_device_local = true;
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bci.size = sz; bci.usage = u; bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ORO_VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &b.buf));
            VkMemoryRequirements req{}; vkGetBufferMemoryRequirements(dev, b.buf, &req);
            uint32_t mt = UINT32_MAX;
            for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
                if ((req.memoryTypeBits & (1u << i)) &&
                    ((mem_props.memoryTypes[i].propertyFlags & want) == want) &&
                    ((mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD) == 0)) {
                    mt = i; break;
                }
            }
            if (mt != UINT32_MAX) {
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                mai.allocationSize = req.size; mai.memoryTypeIndex = mt;
                if (vkAllocateMemory(dev, &mai, nullptr, &b.mem) == VK_SUCCESS) {
                    ORO_VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
                    b.alloc_size = req.size;
                    vram_used_gib += (double)req.size / 1073741824.0;
                    ORO_VK_CHECK(vkMapMemory(dev, b.mem, 0, sz, 0, &b.mapped));
                    return b;
                }
            }
            vkDestroyBuffer(dev, b.buf, nullptr);
        }
        return make_buf(sz, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }

    void upload_chunked(const VkBuf& dst, const void* src, size_t nbytes) {
        if (nbytes == 0 || !src) return;
        if ((VkDeviceSize)nbytes > dst.size) {
            fprintf(stderr, "[OROCHI-VK ERR] upload_chunked overflow: %zu > %llu\n", nbytes, (unsigned long long)dst.size);
            std::exit(1);
        }
        // [v1.2-platform] Zero-staging direct memcpy on mapped HOST_VISIBLE | HOST_COHERENT UMA buffers!
        if (dst.mapped != nullptr && is_igpu) {
            std::memcpy(dst.mapped, src, nbytes);
            std::atomic_thread_fence(std::memory_order_release);
            return;
        }
        const size_t CHUNK = 64ULL * 1024 * 1024;
        VkBuf stg = make_host_pinned_buf(std::min(nbytes, CHUNK), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        const uint8_t* p = (const uint8_t*)src;
        for (size_t off = 0; off < nbytes; off += CHUNK) {
            size_t cur = std::min(CHUNK, nbytes - off);
            std::memcpy(stg.mapped, p + off, cur);
            ORO_VK_CHECK(vkResetCommandBuffer(cmd, 0));
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            ORO_VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
            VkBufferCopy reg{0, off, cur};
            vkCmdCopyBuffer(cmd, stg.buf, dst.buf, 1, &reg);
            ORO_VK_CHECK(vkEndCommandBuffer(cmd));
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
            ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
            ORO_VK_CHECK(vkQueueWaitIdle(queue));
        }
        free_buf(stg);
    }

    // [v2.3.3] Persistent disk VkPipelineCache keyed on (vendorID, deviceID, driverVersion, pipelineCacheUUID).
    // Fail-open to VK_NULL_HANDLE on any I/O or driver rejection; atomic temp+rename on save.
    static void mkdir_p_cache(const std::string& dir) {
#ifndef _WIN32
        std::string cur;
        for (size_t i = 0; i < dir.size(); ++i) {
            cur.push_back(dir[i]);
            if (dir[i] == '/' || i + 1 == dir.size()) {
                if (!cur.empty() && cur != "/") ::mkdir(cur.c_str(), 0700);
            }
        }
#else
        (void)dir;
#endif
    }

    void init_pipeline_cache(const VkPhysicalDeviceProperties& props) {
        pipeline_cache = VK_NULL_HANDLE;
        pipeline_cache_path.clear();
        pipeline_cache_saved_bytes = 0;
        pipeline_cache_dirty = false;
#ifndef _WIN32
        if (const char* noc = std::getenv("OROCHI_NO_PIPELINE_CACHE"); noc && std::atoi(noc) != 0) return;
        std::string base;
        if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && xdg[0] != '\0') {
            base = std::string(xdg) + "/blackadder";
        } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
            base = std::string(home) + "/.cache/blackadder";
        }
        std::vector<uint8_t> init_data;
        if (!base.empty()) {
            char uuid_hex[VK_UUID_SIZE * 2 + 1];
            for (size_t i = 0; i < VK_UUID_SIZE; ++i)
                std::snprintf(uuid_hex + i * 2, 3, "%02x", (unsigned)props.pipelineCacheUUID[i]);
            uuid_hex[VK_UUID_SIZE * 2] = '\0';
            char fname[160];
            std::snprintf(fname, sizeof(fname), "/vk_pc_%04x_%04x_%08x_%s.bin",
                          (unsigned)props.vendorID, (unsigned)props.deviceID,
                          (unsigned)props.driverVersion, uuid_hex);
            pipeline_cache_path = base + fname;
            if (FILE* f = std::fopen(pipeline_cache_path.c_str(), "rb")) {
                std::fseek(f, 0, SEEK_END);
                long sz = std::ftell(f);
                std::fseek(f, 0, SEEK_SET);
                if (sz > 0 && sz <= 64L * 1024L * 1024L) {
                    init_data.resize((size_t)sz);
                    if (std::fread(init_data.data(), 1, (size_t)sz, f) != (size_t)sz) init_data.clear();
                }
                std::fclose(f);
            }
        }
        VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        if (!init_data.empty()) {
            pcci.initialDataSize = init_data.size();
            pcci.pInitialData = init_data.data();
        }
        if (vkCreatePipelineCache(dev, &pcci, nullptr, &pipeline_cache) != VK_SUCCESS) {
            if (!init_data.empty()) {
                pcci.initialDataSize = 0;
                pcci.pInitialData = nullptr;
                if (vkCreatePipelineCache(dev, &pcci, nullptr, &pipeline_cache) != VK_SUCCESS)
                    pipeline_cache = VK_NULL_HANDLE;
            } else {
                pipeline_cache = VK_NULL_HANDLE;
            }
        } else {
            pipeline_cache_saved_bytes = init_data.size();
        }
#else
        (void)props;
#endif
    }

    void save_pipeline_cache() {
#ifndef _WIN32
        if (!dev || pipeline_cache == VK_NULL_HANDLE || pipeline_cache_path.empty() || !pipeline_cache_dirty) return;
        size_t sz = 0;
        if (vkGetPipelineCacheData(dev, pipeline_cache, &sz, nullptr) != VK_SUCCESS || sz == 0 || sz > 64ULL * 1024ULL * 1024ULL)
            return;
        if (sz == pipeline_cache_saved_bytes) { pipeline_cache_dirty = false; return; }
        std::vector<uint8_t> data(sz);
        if (vkGetPipelineCacheData(dev, pipeline_cache, &sz, data.data()) != VK_SUCCESS || sz == 0) return;
        data.resize(sz);
        size_t slash = pipeline_cache_path.find_last_of('/');
        if (slash != std::string::npos) mkdir_p_cache(pipeline_cache_path.substr(0, slash));
        std::string tmp = pipeline_cache_path + ".tmp." + std::to_string((long long)::getpid());
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) return;
        bool ok = (std::fwrite(data.data(), 1, data.size(), f) == data.size()) && (std::fflush(f) == 0);
        if (std::fclose(f) != 0) ok = false;
        if (ok && std::rename(tmp.c_str(), pipeline_cache_path.c_str()) == 0) {
            pipeline_cache_saved_bytes = data.size();
            pipeline_cache_dirty = false;
        } else {
            std::remove(tmp.c_str());
        }
#endif
    }

    void save_and_destroy_pipeline_cache() {
        save_pipeline_cache();
        if (dev && pipeline_cache != VK_NULL_HANDLE) {
            vkDestroyPipelineCache(dev, pipeline_cache, nullptr);
            pipeline_cache = VK_NULL_HANDLE;
        }
    }

    VkPipe make_pipe_mem(const unsigned char* spv, unsigned int spv_len, const std::vector<VkBuf>& bufs, uint32_t pc_sz, bool require_wave32 = false) {
        VkPipe p{};
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv_len; smci.pCode = (const uint32_t*)spv;
        VkShaderModule sm; ORO_VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &sm));

        std::vector<VkDescriptorSetLayoutBinding> binds(bufs.size());
        for (size_t i = 0; i < bufs.size(); ++i)
            binds[i] = {(uint32_t)i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = (uint32_t)binds.size(); dslci.pBindings = binds.data();
        ORO_VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &p.dsl));

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_sz};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1; plci.pSetLayouts = &p.dsl;
        plci.pushConstantRangeCount = pc_sz ? 1 : 0; plci.pPushConstantRanges = pc_sz ? &pcr : nullptr;
        ORO_VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &p.layout));

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT req_sg{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT, nullptr, 32u
        };
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpci.stage.module = sm; cpci.stage.pName = "main";
        if (require_wave32) {
            if (can_force_wave32) {
                cpci.stage.pNext = &req_sg;
                if (has_compute_full_subgroups)
                    cpci.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
            } else if (default_subgroup_size != 32u) {
                fprintf(stderr, "[OROCHI-VK ERR] Pipeline requires Wave32 but GPU '%s' has subgroupSize=%u without subgroup size control!\n",
                        gpu_name.c_str(), default_subgroup_size);
                std::exit(1);
            }
        }
        cpci.layout = p.layout;
        ORO_VK_CHECK(vkCreateComputePipelines(dev, pipeline_cache, 1, &cpci, nullptr, &p.pipe));
        pipeline_cache_dirty = true;
        vkDestroyShaderModule(dev, sm, nullptr);

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)bufs.size()};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
        ORO_VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &p.dpool));
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = p.dpool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &p.dsl;
        ORO_VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &p.dset));

        std::vector<VkDescriptorBufferInfo> dbi(bufs.size());
        std::vector<VkWriteDescriptorSet> wr(bufs.size());
        for (size_t i = 0; i < bufs.size(); ++i) {
            dbi[i] = {bufs[i].buf, 0, bufs[i].size};
            wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, p.dset, (uint32_t)i, 0, 1,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi[i], nullptr};
        }
        vkUpdateDescriptorSets(dev, (uint32_t)wr.size(), wr.data(), 0, nullptr);
        return p;
    }

    inline void barrier() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    inline void transfer_barrier() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    inline void dispatch(const VkPipe& p, const void* pc, uint32_t sz, uint32_t gx) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.dset, 0, nullptr);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sz, pc);
        vkCmdDispatch(cmd, gx, 1, 1);
    }

    inline void dispatch2d(const VkPipe& p, const void* pc, uint32_t sz, uint32_t gx, uint32_t gy) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.dset, 0, nullptr);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sz, pc);
        vkCmdDispatch(cmd, gx, gy, 1);
    }

    void begin_cmd() {
        ORO_VK_CHECK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        ORO_VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    }

    void submit_and_wait() {
        ORO_VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
        ORO_VK_CHECK(vkResetFences(dev, 1, &sync_fence));
        ORO_VK_CHECK(vkQueueSubmit(queue, 1, &si, sync_fence));
        ORO_VK_CHECK(vkWaitForFences(dev, 1, &sync_fence, VK_TRUE, UINT64_MAX));
    }

    // Built-in Vulkan 1.2 Hardware Probe (0.2s real VRAM + memory bandwidth benchmark, 0% CUDA!)
    bool probe_gpu(bool verbose) {
        if (!dev && !init_vulkan()) return false;
        const uint64_t bytes = 256ULL * 1024 * 1024;
        const uint32_t count = (uint32_t)(bytes / 16ULL);
        VkBuf b_in   = make_buf(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkBuf b_sink = make_buf(1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkPipe p_bw  = make_pipe_mem(bw_probe_spv, bw_probe_spv_len, {b_in, b_sink}, 4);

        auto run_once = [&](int iters) {
            begin_cmd();
            for (int i = 0; i < iters; ++i) {
                dispatch(p_bw, &count, 4, 2048);
                barrier();
            }
            submit_and_wait();
        };
        run_once(2); // warmup
        auto t0 = std::chrono::steady_clock::now();
        const int ITERS = 12;
        run_once(ITERS);
        double dt = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        measured_bw_gbs = ((double)bytes * ITERS) / (dt * 1e9);

        free_pipe(p_bw);
        free_buf(b_in);
        free_buf(b_sink);
        vram_used_gib = 0.0;

        double vram_gib = (double)total_vram_bytes / 1073741824.0;
        double raw_gib  = (double)raw_vram_bytes / 1073741824.0;
        double safe_gib = is_igpu ? ((double)calc_igpu_safe_budget(total_vram_bytes) / 1073741824.0) : vram_gib;
        if (verbose) {
            printf("================================================================\n");
            printf("  OROCHI Vulkan 1.2 Hardware Probe (0%% CUDA · 0%% Python)\n");
            printf("================================================================\n");
            printf("  GPU Device        : %s (%s)\n", gpu_name.c_str(), is_igpu ? "iGPU UMA" : "dGPU");
            printf("  VRAM (avail/raw)  : %.2f / %.2f GiB (%s, ReBAR=%s)\n",
                   vram_gib, raw_gib, has_memory_budget ? "budget" : "heap", has_rebar ? "ON" : "OFF");
            if (is_igpu) {
                printf("  UMA Safe Budget   : %.2f GiB (HostAvail=%.2f GiB, Reserve=%.2f GiB)\n",
                       safe_gib, (double)host_avail_bytes / 1073741824.0,
                       (double)igpu_reserve_bytes / 1073741824.0);
            }
            printf("  Subgroup / Wave32 : default=%u (%u-%u) | Wave32=%s%s\n",
                   default_subgroup_size, min_subgroup_size, max_subgroup_size,
                   can_force_wave32 ? "forced" : (default_subgroup_size == 32u ? "native" : "NO"),
                   has_compute_full_subgroups ? "+full" : "");
            printf("  %-18s: %.1f GB/s (measured live)\n", is_igpu ? "Real UMA DDR BW" : "Real GDDR BW", measured_bw_gbs);
            printf("  Max Slab Cap      : %.2f GiB x %d = %.1f GiB (maxSSBO=%.2f GiB)\n",
                   (double)calc_max_slab_bytes() / 1073741824.0, MAX_S4_SLABS,
                   (double)((uint64_t)MAX_S4_SLABS * calc_max_slab_bytes()) / 1073741824.0,
                   (double)max_storage_buffer_range / 1073741824.0);
            printf("  35B MoE (Q4)      : %s\n",
                   (safe_gib >= 7.5) ? "READY (Dual-Brain GPU+RAM)" : "Desktop-safe cap < 7.5 GiB (use <=8B or override OROCHI_IGPU_RESERVE_MB)");
            printf("  27B-31B Dense(Q4) : %s\n",
                   (safe_gib >= 14.5) ? "READY (Max 4-bit S4 + S3/PCIe overflow)"
                   : (is_igpu ? "LIMITED on unified iGPU (desktop-safe reserve active)" : "READY (Dual-Brain GPU+RAM)"));
            printf("  <=14B Dense (Q4)  : %s\n",
                   (safe_gib >= 8.5) ? "FITS 100% ON GPU (4-bit S4)"
                   : (safe_gib >= 4.0 ? "<=8B FITS 100% ON GPU (4-bit S4)" : "Dual-Brain GPU+RAM (4-bit S4)"));
            printf("================================================================\n");
        } else {
            printf("[OROCHI PROBE] %s | %.2f/%.2f GiB VRAM%s | %.1f GB/s BW | Wave32=%s | Vulkan 1.2\n",
                   gpu_name.c_str(), vram_gib, raw_gib, is_igpu ? " (iGPU UMA)" : "", measured_bw_gbs,
                   can_force_wave32 ? "forced" : "native");
        }
        fflush(stdout);
        return true;
    }

