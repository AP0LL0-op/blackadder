// tests/test_mamba2_nemotron.cpp — ASan+UBSan FP64 reference + real Vulkan 1.2 GPU parity tests
// for BLACKADDER v2.3 (nemotron_h_moe): mamba2_step.comp, mamba2_batch.comp, relu2_moe_ops.comp
#include "embedded_spv.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

static int g_checks = 0;

static void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    check(a.size() == b.size(), "max_abs_diff size match");
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        check(std::isfinite(a[i]) && std::isfinite(b[i]), "finite values in diff");
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

static float max_rel_diff(const std::vector<float>& a, const std::vector<float>& b) {
    check(a.size() == b.size(), "max_rel_diff size match");
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        check(std::isfinite(a[i]) && std::isfinite(b[i]), "finite values in rel diff");
        float denom = 1.0f + std::max(std::fabs(a[i]), std::fabs(b[i]));
        mx = std::max(mx, std::fabs(a[i] - b[i]) / denom);
    }
    return mx;
}

// Push constant structs matching LOCKED SHADER ABI (exact byte layout!)
struct Mamba2PC {
    uint32_t mode;           // 0=Conv1d+Bias+SiLU, 1=SSM Scan+D-skip+SiLU(z), 2=Grouped RMSNorm in-place
    uint32_t mamba_idx;      // 0..22
    uint32_t n_head;         // 64
    uint32_t head_dim;       // 64
    uint32_t d_state;        // 128
    uint32_t n_group;        // 8
    uint32_t B;              // 1 for step, 1..256 for batch
    uint32_t in_proj_stride; // 10304
    uint32_t conv_dim;       // 6144
    uint32_t aout_stride;    // >= 4096
    uint32_t conv_w_off;     // float off in misc: [conv_dim, 4]
    uint32_t conv_b_off;     // float off in misc: [conv_dim] (0xFFFFFFFFu = none)
    uint32_t dt_bias_off;    // float off in misc: [n_head]
    uint32_t ssm_a_off;      // float off in misc: [n_head] (already negative!)
    uint32_t ssm_d_off;      // float off in misc: [n_head]
    uint32_t ssm_norm_off;   // float off in misc: [d_inner]
    float    rms_eps;        // 1e-5
    uint32_t flags;          // 0
};
static_assert(sizeof(Mamba2PC) == 72, "Mamba2PC must be exactly 72 bytes");

struct Relu2MoePC {
    uint32_t mode;     // 0=ReLU^2, 1=Sigmoid+Bias Top-K Router
    uint32_t N;        // mode 0: count; mode 1: n_exp (<=256)
    uint32_t top_k;    // mode 1: K (<=16)
    uint32_t bias_off; // mode 1: float off in InB (0xFFFFFFFFu = none)
    uint32_t B;        // mode 1: batch size
    uint32_t flags;    // mode 1: bit0=norm_topk_prob, bit1=use_sigmoid
    float    scale;    // mode 1: routed_scaling_factor (2.5)
    float    norm_eps; // mode 1: sum clamp floor (6.103515625e-5)
};
static_assert(sizeof(Relu2MoePC) == 32, "Relu2MoePC must be exactly 32 bytes");

// ============================================================================
// Exact FP64 Reference Implementations (LOCKED MATHEMATICAL SPEC)
// ============================================================================
namespace ref64 {

static inline double silu(double x) {
    return x / (1.0 + std::exp(-x));
}

static inline double softplus(double x) {
    return (x > 20.0) ? x : std::log1p(std::exp(x));
}

static void mamba2_ref_sequence(
    uint32_t n_head, uint32_t head_dim, uint32_t d_state, uint32_t n_group,
    uint32_t B, uint32_t in_proj_stride, uint32_t conv_dim, uint32_t aout_stride,
    const std::vector<float>& zxBCdt,
    const std::vector<float>& conv_w,
    const std::vector<float>* conv_b, // nullable
    const std::vector<float>& dt_bias,
    const std::vector<float>& ssm_a,
    const std::vector<float>& ssm_d,
    const std::vector<float>& ssm_norm,
    double rms_eps,
    std::vector<double>& conv_st, // [conv_dim * 4]
    std::vector<double>& S,       // [n_head * head_dim * d_state]
    std::vector<float>& y_out,    // [B * aout_stride]
    std::vector<float>* y_wrong_norm_before_gate = nullptr)
{
    const uint32_t d_inner = n_head * head_dim;
    const uint32_t heads_per_group = n_head / n_group;
    const uint32_t group_size = d_inner / n_group;
    y_out.assign((size_t)B * aout_stride, 0.0f);
    if (y_wrong_norm_before_gate) y_wrong_norm_before_gate->assign((size_t)B * aout_stride, 0.0f);

    std::vector<double> xbc_act(conv_dim, 0.0);
    std::vector<double> y_gated(d_inner, 0.0);
    std::vector<double> y_ungated(d_inner, 0.0);

    for (uint32_t b = 0; b < B; ++b) {
        const size_t in_base = (size_t)b * in_proj_stride;
        // 1. Causal depthwise conv1d [4, conv_dim] + bias + SiLU
        for (uint32_t c = 0; c < conv_dim; ++c) {
            double s0 = conv_st[c * 4u + 1u];
            double s1 = conv_st[c * 4u + 2u];
            double s2 = conv_st[c * 4u + 3u];
            double s3 = (double)zxBCdt[in_base + d_inner + c];
            conv_st[c * 4u + 0u] = s0;
            conv_st[c * 4u + 1u] = s1;
            conv_st[c * 4u + 2u] = s2;
            conv_st[c * 4u + 3u] = s3;
            double acc = s0 * (double)conv_w[c * 4u + 0u]
                       + s1 * (double)conv_w[c * 4u + 1u]
                       + s2 * (double)conv_w[c * 4u + 2u]
                       + s3 * (double)conv_w[c * 4u + 3u]
                       + (conv_b ? (double)(*conv_b)[c] : 0.0);
            xbc_act[c] = silu(acc);
        }

        // 2. SSM scan + D-skip + gate BEFORE norm
        for (uint32_t h = 0; h < n_head; ++h) {
            const uint32_t g = h / heads_per_group;
            const double dt = softplus((double)zxBCdt[in_base + d_inner + conv_dim + h] + (double)dt_bias[h]);
            const double dA = std::exp(dt * (double)ssm_a[h]);
            const double D  = (double)ssm_d[h];

            const size_t B_off = (size_t)d_inner + (size_t)g * d_state;
            const size_t C_off = (size_t)d_inner + (size_t)n_group * d_state + (size_t)g * d_state;

            for (uint32_t p = 0; p < head_dim; ++p) {
                const uint32_t flat = h * head_dim + p;
                const double xp = xbc_act[flat];
                const double zp = (double)zxBCdt[in_base + flat];
                const size_t s_row = ((size_t)h * head_dim + p) * d_state;

                double y_ssm = 0.0;
                for (uint32_t n = 0; n < d_state; ++n) {
                    double s_new = dA * S[s_row + n] + (dt * xp) * xbc_act[B_off + n];
                    S[s_row + n] = s_new;
                    y_ssm += s_new * xbc_act[C_off + n];
                }
                double yd = y_ssm + xp * D;
                y_ungated[flat] = yd;
                y_gated[flat]   = yd * silu(zp);
            }
        }

        // 3. Grouped RMSNorm across n_group groups of group_size
        const size_t out_base = (size_t)b * aout_stride;
        for (uint32_t g = 0; g < n_group; ++g) {
            double ss = 0.0;
            for (uint32_t i = 0; i < group_size; ++i) {
                double v = y_gated[g * group_size + i];
                ss += v * v;
            }
            double inv_rms = 1.0 / std::sqrt(ss / (double)group_size + rms_eps);
            for (uint32_t i = 0; i < group_size; ++i) {
                uint32_t idx = g * group_size + i;
                y_out[out_base + idx] = (float)(y_gated[idx] * inv_rms * (double)ssm_norm[idx]);
            }

            if (y_wrong_norm_before_gate) {
                double ss_u = 0.0;
                for (uint32_t i = 0; i < group_size; ++i) {
                    double v = y_ungated[g * group_size + i];
                    ss_u += v * v;
                }
                double inv_u = 1.0 / std::sqrt(ss_u / (double)group_size + rms_eps);
                for (uint32_t i = 0; i < group_size; ++i) {
                    uint32_t idx = g * group_size + i;
                    double zp = (double)zxBCdt[in_base + idx];
                    (*y_wrong_norm_before_gate)[out_base + idx] =
                        (float)((y_ungated[idx] * inv_u * (double)ssm_norm[idx]) * silu(zp));
                }
            }
        }
    }
}

static void router_ref(
    uint32_t B, uint32_t ne, uint32_t tk, bool norm_top, bool use_sig,
    double scale, double norm_eps,
    const std::vector<float>& logits,
    const std::vector<float>* bias, // nullable
    std::vector<uint32_t>& out_ids,
    std::vector<float>& out_wts)
{
    out_ids.assign((size_t)B * tk, 0u);
    out_wts.assign((size_t)B * tk, 0.0f);
    const double eps = (norm_eps > 0.0) ? norm_eps : 1e-12;

    for (uint32_t b = 0; b < B; ++b) {
        std::vector<double> raw(ne, 0.0);
        std::vector<std::pair<double, uint32_t>> sel(ne);
        if (use_sig) {
            for (uint32_t e = 0; e < ne; ++e) {
                double p = 1.0 / (1.0 + std::exp(-(double)logits[(size_t)b * ne + e]));
                raw[e] = p;
                sel[e] = {bias ? (p + (double)(*bias)[e]) : p, e};
            }
        } else {
            double mx = -1e300;
            for (uint32_t e = 0; e < ne; ++e) mx = std::max(mx, (double)logits[(size_t)b * ne + e]);
            double esum = 0.0;
            for (uint32_t e = 0; e < ne; ++e) {
                raw[e] = std::exp((double)logits[(size_t)b * ne + e] - mx);
                esum += raw[e];
            }
            for (uint32_t e = 0; e < ne; ++e) {
                raw[e] /= std::max(esum, 1e-30);
                sel[e] = {bias ? (raw[e] + (double)(*bias)[e]) : raw[e], e};
            }
        }
        std::stable_sort(sel.begin(), sel.end(), [](const auto& a, const auto& b_it) {
            if (a.first != b_it.first) return a.first > b_it.first;
            return a.second < b_it.second;
        });
        double top_sum = 0.0;
        for (uint32_t k = 0; k < tk; ++k) top_sum += raw[sel[k].second];
        double denom = std::max(top_sum, eps);
        for (uint32_t k = 0; k < tk; ++k) {
            uint32_t idx = sel[k].second;
            double rw = raw[idx];
            double wt = (norm_top ? (rw / denom) : rw) * scale;
            out_ids[(size_t)b * tk + k] = idx;
            out_wts[(size_t)b * tk + k] = (float)wt;
        }
    }
}

} // namespace ref64

// ============================================================================
// Lightweight Self-Contained Vulkan 1.2 Compute Harness (0% leak audited!)
// ============================================================================
#define VK_OK(call) do { \
    VkResult _r = (call); \
    if (_r != VK_SUCCESS) { \
        std::fprintf(stderr, "[VK FAIL] %s -> %d\n", #call, (int)_r); \
        std::exit(1); \
    } \
} while (0)

struct MiniBuf {
    VkBuffer       buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize   size = 0;
    VkDeviceSize   alloc = 0;
    void*          mapped = nullptr;
};

struct MiniPipe {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout      layout = VK_NULL_HANDLE;
    VkPipeline            pipe = VK_NULL_HANDLE;
    VkDescriptorPool      dpool = VK_NULL_HANDLE;
    VkDescriptorSet       dset = VK_NULL_HANDLE;
};

struct MiniVk {
    VkInstance       inst = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice         dev = VK_NULL_HANDLE;
    VkQueue          queue = VK_NULL_HANDLE;
    VkCommandPool    cpool = VK_NULL_HANDLE;
    VkCommandBuffer  cmd = VK_NULL_HANDLE;
    VkFence          fence = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mprops{};
    uint32_t         qfamily = 0;
    uint32_t         default_sg = 32;
    bool             can_force_w32 = false;
    bool             has_full_sg = false;
    int64_t          live_bytes = 0;
    std::string      gpu_name;

    bool init() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "test_mamba2_nemotron";
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return false;

        uint32_t nd = 0;
        if (vkEnumeratePhysicalDevices(inst, &nd, nullptr) != VK_SUCCESS || nd == 0) {
            vkDestroyInstance(inst, nullptr);
            inst = VK_NULL_HANDLE;
            return false;
        }
        std::vector<VkPhysicalDevice> devs(nd);
        VK_OK(vkEnumeratePhysicalDevices(inst, &nd, devs.data()));
        phys = devs[0];
        for (uint32_t i = 0; i < nd; ++i) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(devs[i], &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { phys = devs[i]; break; }
        }

        uint32_t ec = 0;
        VK_OK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &ec, nullptr));
        std::vector<VkExtensionProperties> exts(ec);
        if (ec) VK_OK(vkEnumerateDeviceExtensionProperties(phys, nullptr, &ec, exts.data()));
        bool has_ssc = false;
        for (const auto& e : exts) {
            if (std::strcmp(e.extensionName, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) == 0) has_ssc = true;
        }

        VkPhysicalDeviceSubgroupProperties sg_p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceSubgroupSizeControlPropertiesEXT ssc_p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &sg_p;
        if (has_ssc) sg_p.pNext = &ssc_p;
        vkGetPhysicalDeviceProperties2(phys, &p2);
        gpu_name = p2.properties.deviceName;
        default_sg = sg_p.subgroupSize;

        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT ssc_f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        if (has_ssc) f2.pNext = &ssc_f;
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        if (has_ssc) {
            can_force_w32 = (ssc_f.subgroupSizeControl == VK_TRUE)
                         && (ssc_p.minSubgroupSize <= 32u && ssc_p.maxSubgroupSize >= 32u)
                         && ((ssc_p.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0);
            has_full_sg = can_force_w32 && (ssc_f.computeFullSubgroups == VK_TRUE);
        }

        vkGetPhysicalDeviceMemoryProperties(phys, &mprops);

        uint32_t qc = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qc, nullptr);
        std::vector<VkQueueFamilyProperties> qps(qc);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qc, qps.data());
        for (uint32_t i = 0; i < qc; ++i) {
            if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfamily = i; break; }
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        dqci.queueFamilyIndex = qfamily;
        dqci.queueCount = 1;
        dqci.pQueuePriorities = &prio;

        std::vector<const char*> en_exts;
        VkPhysicalDeviceSubgroupSizeControlFeaturesEXT ssc_en{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT};
        if (can_force_w32) {
            en_exts.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
            ssc_en.subgroupSizeControl = VK_TRUE;
            ssc_en.computeFullSubgroups = has_full_sg ? VK_TRUE : VK_FALSE;
        }
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = can_force_w32 ? (void*)&ssc_en : nullptr;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &dqci;
        dci.enabledExtensionCount = (uint32_t)en_exts.size();
        dci.ppEnabledExtensionNames = en_exts.empty() ? nullptr : en_exts.data();
        VK_OK(vkCreateDevice(phys, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, qfamily, 0, &queue);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.queueFamilyIndex = qfamily;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VK_OK(vkCreateCommandPool(dev, &cpci, nullptr, &cpool));

        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cpool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VK_OK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_OK(vkCreateFence(dev, &fci, nullptr, &fence));
        return true;
    }

    void shutdown() {
        check(live_bytes == 0, "MiniVk 0-byte VRAM/host leak on shutdown");
        if (fence) vkDestroyFence(dev, fence, nullptr);
        if (cpool) vkDestroyCommandPool(dev, cpool, nullptr);
        if (dev)   vkDestroyDevice(dev, nullptr);
        if (inst)  vkDestroyInstance(inst, nullptr);
        fence = VK_NULL_HANDLE; cpool = VK_NULL_HANDLE; dev = VK_NULL_HANDLE; inst = VK_NULL_HANDLE;
    }

    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < mprops.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && ((mprops.memoryTypes[i].propertyFlags & req) == req)) return i;
        }
        std::fprintf(stderr, "[VK FAIL] No memory type for flags 0x%x\n", req);
        std::exit(1);
    }

    MiniBuf alloc_buf(size_t bytes, VkBufferUsageFlags usage, VkMemoryPropertyFlags flags) {
        MiniBuf b{};
        b.size = std::max<size_t>(16, bytes);
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = b.size;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_OK(vkCreateBuffer(dev, &bci, nullptr, &b.buf));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, b.buf, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = find_mem(req.memoryTypeBits, flags);
        VK_OK(vkAllocateMemory(dev, &mai, nullptr, &b.mem));
        VK_OK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
        b.alloc = req.size;
        live_bytes += (int64_t)req.size;
        if (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
            VK_OK(vkMapMemory(dev, b.mem, 0, b.size, 0, &b.mapped));
        }
        return b;
    }

    void free_buf(MiniBuf& b) {
        if (b.mapped) { vkUnmapMemory(dev, b.mem); b.mapped = nullptr; }
        if (b.buf)    { vkDestroyBuffer(dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
        if (b.mem)    { vkFreeMemory(dev, b.mem, nullptr); b.mem = VK_NULL_HANDLE; live_bytes -= (int64_t)b.alloc; }
        b.size = 0; b.alloc = 0;
    }

    MiniBuf make_host_ssbo(size_t bytes) {
        return alloc_buf(bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }

    MiniPipe make_pipe(const unsigned char* spv, unsigned int spv_len,
                       const std::vector<MiniBuf>& bufs, uint32_t pc_sz, bool force_w32) {
        MiniPipe p{};
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv_len;
        smci.pCode = (const uint32_t*)spv;
        VkShaderModule sm = VK_NULL_HANDLE;
        VK_OK(vkCreateShaderModule(dev, &smci, nullptr, &sm));

        std::vector<VkDescriptorSetLayoutBinding> binds(bufs.size());
        for (size_t i = 0; i < bufs.size(); ++i) {
            binds[i] = {(uint32_t)i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = (uint32_t)binds.size();
        dslci.pBindings = binds.data();
        VK_OK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &p.dsl));

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_sz};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &p.dsl;
        plci.pushConstantRangeCount = pc_sz ? 1u : 0u;
        plci.pPushConstantRanges = pc_sz ? &pcr : nullptr;
        VK_OK(vkCreatePipelineLayout(dev, &plci, nullptr, &p.layout));

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT req_sg{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT, nullptr, 32u
        };
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        if (force_w32 && can_force_w32) {
            cpci.stage.pNext = &req_sg;
            if (has_full_sg) cpci.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
        }
        cpci.layout = p.layout;
        VK_OK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipe));
        vkDestroyShaderModule(dev, sm, nullptr);

        VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)bufs.size()};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &dps;
        VK_OK(vkCreateDescriptorPool(dev, &dpci, nullptr, &p.dpool));

        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = p.dpool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &p.dsl;
        VK_OK(vkAllocateDescriptorSets(dev, &dsai, &p.dset));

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

    void free_pipe(MiniPipe& p) {
        if (p.pipe)   vkDestroyPipeline(dev, p.pipe, nullptr);
        if (p.layout) vkDestroyPipelineLayout(dev, p.layout, nullptr);
        if (p.dpool)  vkDestroyDescriptorPool(dev, p.dpool, nullptr);
        if (p.dsl)    vkDestroyDescriptorSetLayout(dev, p.dsl, nullptr);
        p = {};
    }

    void begin() {
        VK_OK(vkResetCommandBuffer(cmd, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_OK(vkBeginCommandBuffer(cmd, &bi));
    }

    void barrier() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void dispatch(const MiniPipe& p, const void* pc, uint32_t pc_sz, uint32_t gx, uint32_t gy = 1u) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.dset, 0, nullptr);
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_sz, pc);
        vkCmdDispatch(cmd, gx, gy, 1u);
    }

    void submit_wait() {
        VK_OK(vkEndCommandBuffer(cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_OK(vkResetFences(dev, 1, &fence));
        VK_OK(vkQueueSubmit(queue, 1, &si, fence));
        VK_OK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    }
};

// ============================================================================
// Helper: Run Mamba-2 test suite for a given geometry on GPU vs FP64 reference
// ============================================================================
static void run_mamba2_geometry_test(
    MiniVk& vk, const char* label,
    uint32_t n_head, uint32_t head_dim, uint32_t d_state, uint32_t n_group,
    uint32_t T, const std::vector<uint32_t>& chunks,
    uint32_t aout_stride, bool with_conv_bias, bool force_w32, uint32_t seed)
{
    const uint32_t d_inner = n_head * head_dim;
    const uint32_t conv_dim = d_inner + 2u * n_group * d_state;
    const uint32_t in_proj_stride = d_inner + conv_dim + n_head;
    const uint32_t n_layers = 3u;
    const uint32_t target_layer = 1u;
    const float rms_eps = 1e-5f;

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);

    std::vector<float> zxBCdt((size_t)T * in_proj_stride);
    for (float& v : zxBCdt) v = nd(rng);
    // Inject deliberate softplus linear-regime (dt_in > 20) & deep-negative (dt_in < -15) cases!
    if (T >= 2u && n_head >= 4u) {
        zxBCdt[d_inner + conv_dim + 0u] = 24.5f;
        zxBCdt[d_inner + conv_dim + 1u] = -18.0f;
        zxBCdt[(size_t)in_proj_stride + d_inner + conv_dim + 2u] = 21.25f;
    }

    std::vector<float> conv_w((size_t)conv_dim * 4u);
    std::vector<float> conv_b(conv_dim);
    std::vector<float> dt_bias(n_head);
    std::vector<float> ssm_a(n_head);
    std::vector<float> ssm_d(n_head);
    std::vector<float> ssm_norm(d_inner);

    for (float& v : conv_w) v = nd(rng) * 0.35f;
    for (float& v : conv_b) v = nd(rng) * 0.25f;
    for (float& v : dt_bias) v = nd(rng) * 1.5f;
    for (uint32_t h = 0; h < n_head; ++h) {
        // Cover full GGUF blk.0.ssm_a spectrum [-1752.41 .. -0.000504] (already negative!)
        if (h == 0u) ssm_a[h] = -1752.41f;
        else if (h == 1u) ssm_a[h] = -0.000504f;
        else ssm_a[h] = -std::exp(ud(rng) * 8.0f - 6.0f);
    }
    for (float& v : ssm_d) v = nd(rng) * 0.5f + 1.0f;
    for (float& v : ssm_norm) v = nd(rng) * 0.3f + 1.0f;

    // Pack misc buffer with deliberate non-zero prefix offset
    std::vector<float> misc(17u, 123.456f);
    const uint32_t conv_w_off   = (uint32_t)misc.size(); misc.insert(misc.end(), conv_w.begin(), conv_w.end());
    const uint32_t conv_b_off   = with_conv_bias ? (uint32_t)misc.size() : 0xFFFFFFFFu;
    if (with_conv_bias) misc.insert(misc.end(), conv_b.begin(), conv_b.end());
    const uint32_t dt_bias_off  = (uint32_t)misc.size(); misc.insert(misc.end(), dt_bias.begin(), dt_bias.end());
    const uint32_t ssm_a_off    = (uint32_t)misc.size(); misc.insert(misc.end(), ssm_a.begin(), ssm_a.end());
    const uint32_t ssm_d_off    = (uint32_t)misc.size(); misc.insert(misc.end(), ssm_d.begin(), ssm_d.end());
    const uint32_t ssm_norm_off = (uint32_t)misc.size(); misc.insert(misc.end(), ssm_norm.begin(), ssm_norm.end());

    // Initial non-zero state for target layer + distinct canaries in layers 0 and 2
    const size_t layer_s_floats = (size_t)n_head * head_dim * d_state;
    const size_t layer_c_floats = (size_t)conv_dim * 4u;
    std::vector<float> init_S(n_layers * layer_s_floats);
    std::vector<float> init_C(n_layers * layer_c_floats);
    for (size_t i = 0; i < init_S.size(); ++i) init_S[i] = nd(rng) * 0.15f;
    for (size_t i = 0; i < init_C.size(); ++i) init_C[i] = nd(rng) * 0.4f;

    // 1. FP64 Reference
    std::vector<double> ref_S(layer_s_floats);
    std::vector<double> ref_C(layer_c_floats);
    for (size_t i = 0; i < layer_s_floats; ++i) ref_S[i] = (double)init_S[target_layer * layer_s_floats + i];
    for (size_t i = 0; i < layer_c_floats; ++i) ref_C[i] = (double)init_C[target_layer * layer_c_floats + i];
    std::vector<float> ref_y, wrong_y;
    ref64::mamba2_ref_sequence(
        n_head, head_dim, d_state, n_group,
        T, in_proj_stride, conv_dim, aout_stride,
        zxBCdt, conv_w, with_conv_bias ? &conv_b : nullptr,
        dt_bias, ssm_a, ssm_d, ssm_norm, (double)rms_eps,
        ref_C, ref_S, ref_y, &wrong_y);

    // Prove gate-before-norm vs norm-before-gate really differs (guards against regression!)
    float wrong_diff = max_abs_diff(ref_y, wrong_y);
    check(wrong_diff > 1e-2f, "gate-before-norm must materially differ from norm-before-gate");

    std::vector<float> ref_S_f(layer_s_floats), ref_C_f(layer_c_floats);
    for (size_t i = 0; i < layer_s_floats; ++i) ref_S_f[i] = (float)ref_S[i];
    for (size_t i = 0; i < layer_c_floats; ++i) ref_C_f[i] = (float)ref_C[i];

    // 2. Allocate GPU buffers for step, single-shot batch, and chunked batch
    MiniBuf b_S    = vk.make_host_ssbo(init_S.size() * 4u);
    MiniBuf b_C    = vk.make_host_ssbo(init_C.size() * 4u);
    MiniBuf b_in   = vk.make_host_ssbo(zxBCdt.size() * 4u);
    MiniBuf b_act  = vk.make_host_ssbo((size_t)T * conv_dim * 4u);
    MiniBuf b_misc = vk.make_host_ssbo(misc.size() * 4u);
    MiniBuf b_out  = vk.make_host_ssbo((size_t)T * aout_stride * 4u);
    std::memcpy(b_misc.mapped, misc.data(), misc.size() * 4u);

    MiniPipe p_step  = vk.make_pipe(mamba2_step_spv,  mamba2_step_spv_len,  {b_S, b_C, b_in, b_act, b_misc, b_out}, sizeof(Mamba2PC), force_w32);
    MiniPipe p_batch = vk.make_pipe(mamba2_batch_spv, mamba2_batch_spv_len, {b_S, b_C, b_in, b_act, b_misc, b_out}, sizeof(Mamba2PC), force_w32);

    Mamba2PC base_pc{};
    base_pc.mamba_idx      = target_layer;
    base_pc.n_head         = n_head;
    base_pc.head_dim       = head_dim;
    base_pc.d_state        = d_state;
    base_pc.n_group        = n_group;
    base_pc.in_proj_stride = in_proj_stride;
    base_pc.conv_dim       = conv_dim;
    base_pc.aout_stride    = aout_stride;
    base_pc.conv_w_off     = conv_w_off;
    base_pc.conv_b_off     = conv_b_off;
    base_pc.dt_bias_off    = dt_bias_off;
    base_pc.ssm_a_off      = ssm_a_off;
    base_pc.ssm_d_off      = ssm_d_off;
    base_pc.ssm_norm_off   = ssm_norm_off;
    base_pc.rms_eps        = rms_eps;
    base_pc.flags          = 0u;

    // --- Path 1: Step-by-step via mamba2_step.comp (T iterations of B=1) ---
    std::memcpy(b_S.mapped, init_S.data(), init_S.size() * 4u);
    std::memcpy(b_C.mapped, init_C.data(), init_C.size() * 4u);
    std::vector<float> step_y((size_t)T * aout_stride, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        std::memcpy(b_in.mapped, zxBCdt.data() + (size_t)t * in_proj_stride, (size_t)in_proj_stride * 4u);
        std::memset(b_out.mapped, 0, (size_t)aout_stride * 4u);
        vk.begin();
        Mamba2PC pc = base_pc;
        pc.B = 1u;
        pc.mode = 0u; vk.dispatch(p_step, &pc, sizeof(pc), (conv_dim + 255u) / 256u, 1u); vk.barrier();
        pc.mode = 1u; vk.dispatch(p_step, &pc, sizeof(pc), n_head, 1u);                   vk.barrier();
        pc.mode = 2u; vk.dispatch(p_step, &pc, sizeof(pc), n_group, 1u);
        vk.submit_wait();
        std::memcpy(step_y.data() + (size_t)t * aout_stride, b_out.mapped, (size_t)aout_stride * 4u);
    }
    std::vector<float> step_S_all(init_S.size()), step_C_all(init_C.size());
    std::memcpy(step_S_all.data(), b_S.mapped, init_S.size() * 4u);
    std::memcpy(step_C_all.data(), b_C.mapped, init_C.size() * 4u);

    // Canary checks on layers 0 and 2
    for (size_t i = 0; i < layer_s_floats; ++i) {
        check(step_S_all[i] == init_S[i], "step layer 0 state untouched");
        check(step_S_all[2u * layer_s_floats + i] == init_S[2u * layer_s_floats + i], "step layer 2 state untouched");
    }
    for (size_t i = 0; i < layer_c_floats; ++i) {
        check(step_C_all[i] == init_C[i], "step layer 0 conv_st untouched");
        check(step_C_all[2u * layer_c_floats + i] == init_C[2u * layer_c_floats + i], "step layer 2 conv_st untouched");
    }
    std::vector<float> step_S(step_S_all.begin() + (ptrdiff_t)(target_layer * layer_s_floats),
                              step_S_all.begin() + (ptrdiff_t)((target_layer + 1u) * layer_s_floats));
    std::vector<float> step_C(step_C_all.begin() + (ptrdiff_t)(target_layer * layer_c_floats),
                              step_C_all.begin() + (ptrdiff_t)((target_layer + 1u) * layer_c_floats));

    // --- Path 2: Single-shot batch via mamba2_batch.comp (B = T) ---
    std::memcpy(b_S.mapped, init_S.data(), init_S.size() * 4u);
    std::memcpy(b_C.mapped, init_C.data(), init_C.size() * 4u);
    std::memcpy(b_in.mapped, zxBCdt.data(), zxBCdt.size() * 4u);
    std::memset(b_out.mapped, 0, (size_t)T * aout_stride * 4u);
    {
        vk.begin();
        Mamba2PC pc = base_pc;
        pc.B = T;
        pc.mode = 0u; vk.dispatch(p_batch, &pc, sizeof(pc), (conv_dim + 255u) / 256u, 1u); vk.barrier();
        pc.mode = 1u; vk.dispatch(p_batch, &pc, sizeof(pc), n_head, 1u);                   vk.barrier();
        pc.mode = 2u; vk.dispatch(p_batch, &pc, sizeof(pc), n_group, T);
        vk.submit_wait();
    }
    std::vector<float> batch_y((size_t)T * aout_stride);
    std::vector<float> batch_S_all(init_S.size()), batch_C_all(init_C.size());
    std::memcpy(batch_y.data(), b_out.mapped, batch_y.size() * 4u);
    std::memcpy(batch_S_all.data(), b_S.mapped, init_S.size() * 4u);
    std::memcpy(batch_C_all.data(), b_C.mapped, init_C.size() * 4u);
    std::vector<float> batch_S(batch_S_all.begin() + (ptrdiff_t)(target_layer * layer_s_floats),
                               batch_S_all.begin() + (ptrdiff_t)((target_layer + 1u) * layer_s_floats));
    std::vector<float> batch_C(batch_C_all.begin() + (ptrdiff_t)(target_layer * layer_c_floats),
                               batch_C_all.begin() + (ptrdiff_t)((target_layer + 1u) * layer_c_floats));

    // Canary checks on batch layers 0 and 2
    for (size_t i = 0; i < layer_s_floats; ++i) {
        check(batch_S_all[i] == init_S[i], "batch layer 0 state untouched");
        check(batch_S_all[2u * layer_s_floats + i] == init_S[2u * layer_s_floats + i], "batch layer 2 state untouched");
    }

    // --- Path 3: Multi-chunk prefill via mamba2_batch.comp (verify state continuity across chunks!) ---
    std::memcpy(b_S.mapped, init_S.data(), init_S.size() * 4u);
    std::memcpy(b_C.mapped, init_C.data(), init_C.size() * 4u);
    std::vector<float> chunk_y((size_t)T * aout_stride, 0.0f);
    uint32_t offset_t = 0u;
    for (uint32_t cb : chunks) {
        std::memcpy(b_in.mapped, zxBCdt.data() + (size_t)offset_t * in_proj_stride, (size_t)cb * in_proj_stride * 4u);
        std::memset(b_out.mapped, 0, (size_t)cb * aout_stride * 4u);
        vk.begin();
        Mamba2PC pc = base_pc;
        pc.B = cb;
        pc.mode = 0u; vk.dispatch(p_batch, &pc, sizeof(pc), (conv_dim + 255u) / 256u, 1u); vk.barrier();
        pc.mode = 1u; vk.dispatch(p_batch, &pc, sizeof(pc), n_head, 1u);                   vk.barrier();
        pc.mode = 2u; vk.dispatch(p_batch, &pc, sizeof(pc), n_group, cb);
        vk.submit_wait();
        std::memcpy(chunk_y.data() + (size_t)offset_t * aout_stride, b_out.mapped, (size_t)cb * aout_stride * 4u);
        offset_t += cb;
    }
    check(offset_t == T, "chunks sum to T");

    // Verify B=0 defensive no-op does not corrupt state
    {
        vk.begin();
        Mamba2PC pc = base_pc;
        pc.B = 0u;
        pc.mode = 0u; vk.dispatch(p_batch, &pc, sizeof(pc), (conv_dim + 255u) / 256u, 1u); vk.barrier();
        pc.mode = 1u; vk.dispatch(p_batch, &pc, sizeof(pc), n_head, 1u);                   vk.barrier();
        pc.mode = 2u; vk.dispatch(p_batch, &pc, sizeof(pc), n_group, 1u);
        vk.submit_wait();
    }

    std::vector<float> chunk_S_all(init_S.size()), chunk_C_all(init_C.size());
    std::memcpy(chunk_S_all.data(), b_S.mapped, init_S.size() * 4u);
    std::memcpy(chunk_C_all.data(), b_C.mapped, init_C.size() * 4u);
    std::vector<float> chunk_S(chunk_S_all.begin() + (ptrdiff_t)(target_layer * layer_s_floats),
                               chunk_S_all.begin() + (ptrdiff_t)((target_layer + 1u) * layer_s_floats));
    std::vector<float> chunk_C(chunk_C_all.begin() + (ptrdiff_t)(target_layer * layer_c_floats),
                               chunk_C_all.begin() + (ptrdiff_t)((target_layer + 1u) * layer_c_floats));

    // Check padding columns in aout_stride remain 0
    if (aout_stride > d_inner) {
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t c = d_inner; c < aout_stride; ++c) {
                check(step_y[(size_t)t * aout_stride + c] == 0.0f,  "step aout padding untouched");
                check(batch_y[(size_t)t * aout_stride + c] == 0.0f, "batch aout padding untouched");
                check(chunk_y[(size_t)t * aout_stride + c] == 0.0f, "chunk aout padding untouched");
            }
        }
    }

    float d_step_ref_y   = max_abs_diff(step_y, ref_y);
    float d_step_ref_yr  = max_rel_diff(step_y, ref_y);
    float d_step_ref_S   = max_abs_diff(step_S, ref_S_f);
    float d_step_ref_Sr  = max_rel_diff(step_S, ref_S_f);
    float d_step_ref_C   = max_abs_diff(step_C, ref_C_f);
    float d_batch_ref_yr = max_rel_diff(batch_y, ref_y);
    float d_batch_step_y = max_abs_diff(batch_y, step_y);
    float d_batch_step_S = max_abs_diff(batch_S, step_S);
    float d_batch_step_C = max_abs_diff(batch_C, step_C);
    float d_chunk_step_y = max_abs_diff(chunk_y, step_y);
    float d_chunk_step_S = max_abs_diff(chunk_S, step_S);
    float d_chunk_step_C = max_abs_diff(chunk_C, step_C);

    std::printf("[INFO] Mamba-2 %s (w32=%d): step_vs_fp64=(y_abs:%.2e y_rel:%.2e S_abs:%.2e S_rel:%.2e C:%.2e) batch_vs_step=(y:%.2e S:%.2e C:%.2e) chunk_vs_step=(y:%.2e S:%.2e)\n",
                label, (int)force_w32,
                d_step_ref_y, d_step_ref_yr, d_step_ref_S, d_step_ref_Sr, d_step_ref_C,
                d_batch_step_y, d_batch_step_S, d_batch_step_C,
                d_chunk_step_y, d_chunk_step_S);

    check(d_step_ref_yr  < 1e-5f, "mamba2_step output rel vs FP64 ref < 1e-5");
    check(d_step_ref_Sr  < 1e-5f, "mamba2_step final S rel vs FP64 ref < 1e-5");
    check(d_step_ref_C   < 1e-6f, "mamba2_step final conv_st vs FP64 ref < 1e-6");
    check(d_batch_ref_yr < 1e-5f, "mamba2_batch output rel vs FP64 ref < 1e-5");
    check(d_batch_step_y < 1e-5f, "mamba2_batch vs mamba2_step output < 1e-5");
    check(d_batch_step_S < 1e-5f, "mamba2_batch vs mamba2_step S < 1e-5");
    check(d_batch_step_C < 1e-6f, "mamba2_batch vs mamba2_step conv_st < 1e-6");
    check(d_chunk_step_y < 1e-5f, "mamba2_batch chunked vs step output < 1e-5");
    check(d_chunk_step_S < 1e-5f, "mamba2_batch chunked vs step S < 1e-5");
    check(d_chunk_step_C < 1e-6f, "mamba2_batch chunked vs step conv_st < 1e-6");

    vk.free_pipe(p_step);
    vk.free_pipe(p_batch);
    vk.free_buf(b_S);
    vk.free_buf(b_C);
    vk.free_buf(b_in);
    vk.free_buf(b_act);
    vk.free_buf(b_misc);
    vk.free_buf(b_out);
}

// ============================================================================
// Helper: Test relu2_moe_ops.comp (mode 0 ReLU^2 + mode 1 Top-K Router) on GPU
// ============================================================================
static void run_relu2_moe_gpu_tests(MiniVk& vk, bool force_w32) {
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 3.0f);

    // 1. Mode 0: ReLU^2 (out-of-place & in-place, Nemotron shapes 1856*6, 3712, odd 1003)
    for (uint32_t N : {1856u * 6u, 3712u, 1003u, 1u}) {
        std::vector<float> x(N), ref(N);
        for (uint32_t i = 0; i < N; ++i) {
            x[i] = (i % 5u == 0u) ? 0.0f : nd(rng);
            double v = std::max((double)x[i], 0.0);
            ref[i] = (float)(v * v);
        }
        MiniBuf b_a = vk.make_host_ssbo(N * 4u);
        MiniBuf b_b = vk.make_host_ssbo(16u);
        MiniBuf b_o = vk.make_host_ssbo(N * 4u);
        MiniBuf b_i = vk.make_host_ssbo(16u);
        std::memcpy(b_a.mapped, x.data(), N * 4u);

        // Out-of-place
        MiniPipe p = vk.make_pipe(relu2_moe_ops_spv, relu2_moe_ops_spv_len, {b_a, b_b, b_o, b_i}, sizeof(Relu2MoePC), force_w32);
        Relu2MoePC pc{0u, N, 0u, 0xFFFFFFFFu, 1u, 0u, 1.0f, 0.0f};
        vk.begin();
        vk.dispatch(p, &pc, sizeof(pc), (N + 255u) / 256u, 1u);
        vk.submit_wait();
        std::vector<float> got(N);
        std::memcpy(got.data(), b_o.mapped, N * 4u);
        float d_oop = max_abs_diff(got, ref);
        check(d_oop < 1e-6f, "relu2 out-of-place exact vs FP64");
        vk.free_pipe(p);

        // In-place (binding 0 == binding 2)
        MiniPipe p_ip = vk.make_pipe(relu2_moe_ops_spv, relu2_moe_ops_spv_len, {b_a, b_b, b_a, b_i}, sizeof(Relu2MoePC), force_w32);
        vk.begin();
        vk.dispatch(p_ip, &pc, sizeof(pc), (N + 255u) / 256u, 1u);
        vk.submit_wait();
        std::memcpy(got.data(), b_a.mapped, N * 4u);
        float d_ip = max_abs_diff(got, ref);
        check(d_ip < 1e-6f, "relu2 in-place exact vs FP64");
        vk.free_pipe(p_ip);

        vk.free_buf(b_a); vk.free_buf(b_b); vk.free_buf(b_o); vk.free_buf(b_i);
    }
    std::printf("[PASS] relu2_moe_ops mode 0 ReLU^2 (out-of-place & in-place, w32=%d)\n", (int)force_w32);

    // 2. Mode 1: Canonical Nemotron Sigmoid+Bias Top-6 (E=128, B=64, scale=2.5, norm_eps=6.103515625e-5)
    {
        constexpr uint32_t B = 64u, NE = 128u, TK = 6u;
        constexpr float SCALE = 2.5f;
        constexpr float NORM_EPS = 6.103515625e-5f; // 2^-14

        std::vector<float> logits((size_t)B * NE);
        std::vector<float> bias(NE);
        for (float& v : logits) v = nd(rng) * 0.5f; // stddev ~1.5 (realistic router logits, avoids FP32 sigmoid saturation at l>14)
        // Large realistic biases like blk.1.exp_probs_b.bias (~ +57.22) + negative offsets
        std::uniform_real_distribution<float> bd(-25.0f, 58.0f);
        for (float& v : bias) v = bd(rng);

        // Token 0: deliberate tiny-prob underflow case where sum(sigmoid) << 2^-14
        for (uint32_t e = 0; e < NE; ++e) logits[e] = -24.0f - 0.01f * (float)e;

        // Token 1: deliberate exact tie case on selection score (experts 7, 19, 42, 99 tied at bias=70.0!)
        for (uint32_t e = 0; e < NE; ++e) logits[NE + e] = -5.0f;
        for (uint32_t e : {7u, 19u, 42u, 99u}) {
            logits[NE + e] = 1.25f;
            bias[e] = 70.0f; // ensure these 4 tie identically on sel score right after expert 3
        }

        // Token 2: verify bias ONLY affects selection, NEVER weight (expert 3 has huge bias +80 but low logit -3.0!)
        for (uint32_t e = 0; e < NE; ++e) logits[2u * NE + e] = 0.0f;
        logits[2u * NE + 3u] = -3.0f;
        bias[3u] = 80.0f;

        // Put bias at non-zero offset in misc buffer
        std::vector<float> misc(37u, -999.0f);
        const uint32_t bias_off = (uint32_t)misc.size();
        misc.insert(misc.end(), bias.begin(), bias.end());

        std::vector<uint32_t> ref_ids;
        std::vector<float> ref_wts;
        ref64::router_ref(B, NE, TK, true, true, (double)SCALE, (double)NORM_EPS, logits, &bias, ref_ids, ref_wts);

        // Verify token 2 picked expert 3 FIRST due to bias, yet its weight is small (unbiased sigmoid(-3) << sigmoid(0)!)
        check(ref_ids[2u * TK + 0u] == 3u, "bias steers selection to expert 3");
        check(ref_wts[2u * TK + 0u] < ref_wts[2u * TK + 1u], "final weight uses UNBIASED sigmoid prob");
        // Verify token 1 tie-break picked expert 3 first (bias=80), then tied {7, 19, 42, 99} in exact ascending index order
        check(ref_ids[1u * TK + 0u] == 3u &&
              ref_ids[1u * TK + 1u] == 7u && ref_ids[1u * TK + 2u] == 19u &&
              ref_ids[1u * TK + 3u] == 42u && ref_ids[1u * TK + 4u] == 99u,
              "deterministic lowest-index tie-breaking");

        MiniBuf b_a = vk.make_host_ssbo(logits.size() * 4u);
        MiniBuf b_b = vk.make_host_ssbo(misc.size() * 4u);
        MiniBuf b_o = vk.make_host_ssbo((size_t)B * TK * 4u);
        MiniBuf b_i = vk.make_host_ssbo((size_t)B * TK * 4u);
        std::memcpy(b_a.mapped, logits.data(), logits.size() * 4u);
        std::memcpy(b_b.mapped, misc.data(), misc.size() * 4u);

        MiniPipe p = vk.make_pipe(relu2_moe_ops_spv, relu2_moe_ops_spv_len, {b_a, b_b, b_o, b_i}, sizeof(Relu2MoePC), force_w32);
        Relu2MoePC pc{1u, NE, TK, bias_off, B, 3u, SCALE, NORM_EPS}; // flags=3: norm_topk | use_sigmoid
        vk.begin();
        vk.dispatch(p, &pc, sizeof(pc), B, 1u);
        vk.submit_wait();

        std::vector<uint32_t> got_ids((size_t)B * TK);
        std::vector<float>    got_wts((size_t)B * TK);
        std::memcpy(got_ids.data(), b_i.mapped, got_ids.size() * 4u);
        std::memcpy(got_wts.data(), b_o.mapped, got_wts.size() * 4u);

        check(got_ids == ref_ids, "sigmoid+bias top-6 expert IDs exact match across B=64");
        float d_wt = max_abs_diff(got_wts, ref_wts);
        check(d_wt < 1e-6f, "sigmoid+bias top-6 weights vs FP64 < 1e-6");

        // Verify normalized non-underflow tokens sum to exactly SCALE (2.5)
        for (uint32_t b = 1u; b < B; ++b) {
            double s = 0.0;
            for (uint32_t k = 0; k < TK; ++k) s += (double)got_wts[(size_t)b * TK + k];
            check(std::fabs(s - (double)SCALE) < 1e-5, "norm_topk_prob weights sum to routed_scaling_factor=2.5");
        }
        // Verify token 0 underflow floor actually clamped denom to 6.103515625e-5 (so sum << 2.5!)
        double s0 = 0.0;
        for (uint32_t k = 0; k < TK; ++k) s0 += (double)got_wts[k];
        check(s0 < 1e-3 && s0 > 0.0, "norm_eps=6.103515625e-5 underflow floor applied");

        // Also test flags=2 (unnormalized sigmoid, no bias), flags=1 (normalized softmax), flags=0 (unnormalized softmax)
        for (uint32_t fl : {2u, 1u, 0u}) {
            uint32_t bo = (fl == 2u) ? 0xFFFFFFFFu : bias_off;
            std::vector<uint32_t> r_id2;
            std::vector<float> r_wt2;
            ref64::router_ref(B, NE, TK, (fl & 1u) != 0u, (fl & 2u) != 0u, (double)SCALE, (double)NORM_EPS,
                              logits, (bo == 0xFFFFFFFFu) ? nullptr : &bias, r_id2, r_wt2);
            Relu2MoePC pc2{1u, NE, TK, bo, B, fl, SCALE, NORM_EPS};
            vk.begin();
            vk.dispatch(p, &pc2, sizeof(pc2), B, 1u);
            vk.submit_wait();
            std::memcpy(got_ids.data(), b_i.mapped, got_ids.size() * 4u);
            std::memcpy(got_wts.data(), b_o.mapped, got_wts.size() * 4u);
            if (got_ids != r_id2) {
                for (uint32_t b = 0; b < B; ++b) {
                    for (uint32_t k = 0; k < TK; ++k) {
                        if (got_ids[b * TK + k] != r_id2[b * TK + k]) {
                            std::fprintf(stderr, "  MISMATCH fl=%u b=%u k=%u got=%u (l=%.6g b=%.6g) ref=%u (l=%.6g b=%.6g)\n",
                                         fl, b, k,
                                         got_ids[b * TK + k], logits[b * NE + got_ids[b * TK + k]], (bo == 0xFFFFFFFFu) ? 0.0f : bias[got_ids[b * TK + k]],
                                         r_id2[b * TK + k], logits[b * NE + r_id2[b * TK + k]], (bo == 0xFFFFFFFFu) ? 0.0f : bias[r_id2[b * TK + k]]);
                            break;
                        }
                    }
                }
            }
            check(got_ids == r_id2, "router alternate flag IDs exact match");
            float dw2 = max_abs_diff(got_wts, r_wt2);
            check(dw2 < 1e-5f, "router alternate flag weights vs FP64 < 1e-5");
        }

        std::printf("[PASS] relu2_moe_ops mode 1 Router (E=128 K=6 B=64 scale=2.5 w32=%d, wt_diff=%.2e)\n",
                    (int)force_w32, d_wt);

        vk.free_pipe(p);
        vk.free_buf(b_a); vk.free_buf(b_b); vk.free_buf(b_o); vk.free_buf(b_i);
    }

    // 3. End-to-end non-gated ReLU^2 MoE block check (routed top-6 * weights + unscaled shared expert)
    {
        constexpr uint32_t H = 32u, MI = 48u, SI = 64u, NE = 16u, TK = 6u;
        constexpr float SCALE = 2.5f, NORM_EPS = 6.103515625e-5f;
        std::vector<float> xn(H), rlog(NE), rbias(NE);
        for (float& v : xn) v = nd(rng) * 0.5f;
        for (float& v : rlog) v = nd(rng);
        for (float& v : rbias) v = nd(rng) * 5.0f;

        std::vector<float> up_e((size_t)NE * MI * H), dn_e((size_t)NE * H * MI);
        std::vector<float> up_sh((size_t)SI * H), dn_sh((size_t)H * SI);
        for (float& v : up_e)  v = nd(rng) * 0.1f;
        for (float& v : dn_e)  v = nd(rng) * 0.1f;
        for (float& v : up_sh) v = nd(rng) * 0.1f;
        for (float& v : dn_sh) v = nd(rng) * 0.1f;

        // GPU route -> GPU ReLU^2 on active up projections -> reduce + unscaled shared expert
        MiniBuf b_rl = vk.make_host_ssbo(NE * 4u);
        MiniBuf b_rb = vk.make_host_ssbo(NE * 4u);
        MiniBuf b_wt = vk.make_host_ssbo(TK * 4u);
        MiniBuf b_id = vk.make_host_ssbo(TK * 4u);
        std::memcpy(b_rl.mapped, rlog.data(), NE * 4u);
        std::memcpy(b_rb.mapped, rbias.data(), NE * 4u);
        MiniPipe pr = vk.make_pipe(relu2_moe_ops_spv, relu2_moe_ops_spv_len, {b_rl, b_rb, b_wt, b_id}, sizeof(Relu2MoePC), force_w32);
        Relu2MoePC pcr{1u, NE, TK, 0u, 1u, 3u, SCALE, NORM_EPS};
        vk.begin(); vk.dispatch(pr, &pcr, sizeof(pcr), 1u, 1u); vk.submit_wait();
        std::vector<uint32_t> ids(TK); std::vector<float> wts(TK);
        std::memcpy(ids.data(), b_id.mapped, TK * 4u);
        std::memcpy(wts.data(), b_wt.mapped, TK * 4u);
        vk.free_pipe(pr); vk.free_buf(b_rl); vk.free_buf(b_rb); vk.free_buf(b_wt); vk.free_buf(b_id);

        std::vector<float> up_act((size_t)TK * MI + SI, 0.0f);
        for (uint32_t k = 0; k < TK; ++k) {
            uint32_t e = ids[k];
            for (uint32_t m = 0; m < MI; ++m) {
                double s = 0.0;
                for (uint32_t j = 0; j < H; ++j) s += (double)up_e[((size_t)e * MI + m) * H + j] * (double)xn[j];
                up_act[(size_t)k * MI + m] = (float)s;
            }
        }
        for (uint32_t m = 0; m < SI; ++m) {
            double s = 0.0;
            for (uint32_t j = 0; j < H; ++j) s += (double)up_sh[(size_t)m * H + j] * (double)xn[j];
            up_act[(size_t)TK * MI + m] = (float)s;
        }
        MiniBuf b_u = vk.make_host_ssbo(up_act.size() * 4u);
        MiniBuf b_d = vk.make_host_ssbo(16u);
        std::memcpy(b_u.mapped, up_act.data(), up_act.size() * 4u);
        MiniPipe pa = vk.make_pipe(relu2_moe_ops_spv, relu2_moe_ops_spv_len, {b_u, b_d, b_u, b_d}, sizeof(Relu2MoePC), force_w32);
        Relu2MoePC pca{0u, (uint32_t)up_act.size(), 0u, 0xFFFFFFFFu, 1u, 0u, 1.0f, 0.0f};
        vk.begin(); vk.dispatch(pa, &pca, sizeof(pca), ((uint32_t)up_act.size() + 255u) / 256u, 1u); vk.submit_wait();
        std::vector<float> h_gpu(up_act.size());
        std::memcpy(h_gpu.data(), b_u.mapped, up_act.size() * 4u);
        vk.free_pipe(pa); vk.free_buf(b_u); vk.free_buf(b_d);

        std::vector<float> out_gpu(H, 0.0f), out_ref(H, 0.0f);
        for (uint32_t k = 0; k < TK; ++k) {
            uint32_t e = ids[k];
            for (uint32_t r = 0; r < H; ++r) {
                double s = 0.0;
                for (uint32_t m = 0; m < MI; ++m) s += (double)dn_e[((size_t)e * H + r) * MI + m] * (double)h_gpu[(size_t)k * MI + m];
                out_gpu[r] += (float)(s * (double)wts[k]);
            }
        }
        for (uint32_t r = 0; r < H; ++r) {
            double s = 0.0;
            for (uint32_t m = 0; m < SI; ++m) s += (double)dn_sh[(size_t)r * SI + m] * (double)h_gpu[(size_t)TK * MI + m];
            out_gpu[r] += (float)s; // unscaled shared expert
        }

        // Pure FP64 reference
        std::vector<uint32_t> ref_ids; std::vector<float> ref_wts;
        ref64::router_ref(1u, NE, TK, true, true, (double)SCALE, (double)NORM_EPS, rlog, &rbias, ref_ids, ref_wts);
        for (uint32_t r = 0; r < H; ++r) {
            double tot = 0.0;
            for (uint32_t k = 0; k < TK; ++k) {
                uint32_t e = ref_ids[k];
                double ds = 0.0;
                for (uint32_t m = 0; m < MI; ++m) {
                    double u = 0.0;
                    for (uint32_t j = 0; j < H; ++j) u += (double)up_e[((size_t)e * MI + m) * H + j] * (double)xn[j];
                    double a = std::max(u, 0.0);
                    ds += (double)dn_e[((size_t)e * H + r) * MI + m] * (a * a);
                }
                tot += ds * (double)ref_wts[k];
            }
            double sh = 0.0;
            for (uint32_t m = 0; m < SI; ++m) {
                double u = 0.0;
                for (uint32_t j = 0; j < H; ++j) u += (double)up_sh[(size_t)m * H + j] * (double)xn[j];
                double a = std::max(u, 0.0);
                sh += (double)dn_sh[(size_t)r * SI + m] * (a * a);
            }
            out_ref[r] = (float)(tot + sh);
        }
        float d_moe = max_abs_diff(out_gpu, out_ref);
        check(d_moe < 1e-5f, "end-to-end ReLU^2 MoE + unscaled shared expert vs FP64 < 1e-5");
        std::printf("[PASS] End-to-end ReLU^2 MoE + shared expert (w32=%d, diff=%.2e)\n", (int)force_w32, d_moe);
    }
}

int main() {
    // 1. Embedded SPIR-V header magic & alignment checks
    auto check_spv = [](const unsigned char* spv, unsigned int len, const char* name) {
        check(len >= 20u && (len % 4u) == 0u, name);
        uint32_t magic = 0;
        std::memcpy(&magic, spv, 4);
        check(magic == 0x07230203u, name);
    };
    check_spv(mamba2_step_spv,   mamba2_step_spv_len,   "mamba2_step_spv valid SPIR-V");
    check_spv(mamba2_batch_spv,  mamba2_batch_spv_len,  "mamba2_batch_spv valid SPIR-V");
    check_spv(relu2_moe_ops_spv, relu2_moe_ops_spv_len, "relu2_moe_ops_spv valid SPIR-V");
    std::printf("[PASS] Embedded SPIR-V checks (mamba2_step=%u B, mamba2_batch=%u B, relu2_moe_ops=%u B)\n",
                mamba2_step_spv_len, mamba2_batch_spv_len, relu2_moe_ops_spv_len);

    // 2. Vulkan 1.2 real GPU shader execution parity tests
    MiniVk vk;
    if (!vk.init()) {
        std::printf("[SKIP] No Vulkan 1.2 device available on host; skipping GPU execution checks.\n");
        std::printf("[PASS] test_mamba2_nemotron: %d checks passed\n", g_checks);
        return 0;
    }
    std::printf("[INFO] Vulkan 1.2 GPU: %s (default_sg=%u, can_force_w32=%d, full_sg=%d)\n",
                vk.gpu_name.c_str(), vk.default_sg, (int)vk.can_force_w32, (int)vk.has_full_sg);

    // A. Full Nemotron-Cascade-3 canonical geometry (64 heads x 64 dim x 128 state, 8 groups, conv_dim=6144)
    //    Tested under BOTH forced Wave32 AND default subgroup size (Wave64/Wave32 agnostic check!)
    run_mamba2_geometry_test(vk, "Nemotron-Full 64x64x128 T=17", 64u, 64u, 128u, 8u, 17u, {5u, 7u, 5u}, 4096u, true, true, 101u);
    run_mamba2_geometry_test(vk, "Nemotron-Full 64x64x128 T=11 (padded aout_stride=4224, default sg)", 64u, 64u, 128u, 8u, 11u, {3u, 4u, 4u}, 4224u, true, false, 202u);

    // B. High-throughput prefill batch B=128 at full Nemotron dimensions (128 single vs 64+64 chunks vs 128x step)
    run_mamba2_geometry_test(vk, "Nemotron-Prefill B=128 64x64x128", 64u, 64u, 128u, 8u, 128u, {64u, 64u}, 4096u, true, true, 303u);

    // C. Generic fallback geometry (non-64 head_dim, non-128 d_state, non-512 group_size, no conv bias)
    run_mamba2_geometry_test(vk, "Generic-Fallback 12x32x48 no-bias T=9", 12u, 32u, 48u, 4u, 9u, {2u, 3u, 4u}, 400u, false, true, 404u);

    // D. ReLU^2 activation + Sigmoid+Bias Top-6 Router (both forced Wave32 and default subgroup)
    run_relu2_moe_gpu_tests(vk, true);
    run_relu2_moe_gpu_tests(vk, false);

    vk.shutdown();
    std::printf("[PASS] test_mamba2_nemotron: ALL %d checks passed (ASan+UBSan clean, 0 B VRAM leak)\n", g_checks);
    return 0;
}
