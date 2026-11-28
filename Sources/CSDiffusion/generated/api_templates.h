#ifndef __SD_API_TEMPLATES_H__
#define __SD_API_TEMPLATES_H__
#include <map>
#include <string>
#include <string_view>
namespace sd::api::templates {
inline const std::map<std::string, std::string_view> sources = {
{"image", R"SD_DGL(# version: 0.0.0

var {
{{variables}}
}

{% include "image_helpers" %}

fn main({{inputs}}) {
    base_model = {{model_loader}}(model_path{{model_options}})
    base_text = load_text_encoder(text_path{{text_options}})
    vae = {{vae_loader}}(vae_path{{vae_options}})
{{loras}}
    model = {{patched_model}}
    text = {{patched_text}}
    encode_rng = make_rng(rng_type, seed = seed)
{% if flags.has_init %}
    source = fit_canvas(input_image, width, height, mode = "nearest")
    image_base = {{from_vae}}(vae, vae_encode(vae, image::to_f32(source, channels = {{channels}}), rng = encode_rng{{vae_run_options}}))
{% else %}
    image_base = tensor::zeros(latent_shape(vae, width = width, height = height))
{% endif %}
    base = image_base
{% if flags.control_image %}
    control_pixels = image::to_f32(fit_canvas(input_control, width, height, mode = "nearest"), channels = 3)
{% if flags.native_control %}
    control_latent = {{from_vae}}(vae, vae_encode(vae, control_pixels, rng = encode_rng{{vae_run_options}}))
{% else %}
    control_model = controlnet::load(control_path{{control_options}})
{% if flags.z_control %}
    control_encoded = {{from_vae}}(vae, vae_encode(vae, control_pixels, rng = encode_rng, posterior = "mode"{{vae_run_options}}))
    control_hint = tensor::pad(control_encoded, [0, 0, 0, 0, 0, 33 - tensor::shape(control_encoded)[2]])
{% endif %}
{% endif %}
{% endif %}
{% if flags.separate_negative_model %}
    negative_model = load_dit(negative_model_path{{model_options}})
{% endif %}
    positive_text = encode_prompt(text, prompt, width = width, height = height{{prompt_options}})
{% if flags.minit2i %}
    negative_text = zero_out(positive_text, fields = ["vector"])
{% elif flags.ming %}
    negative_text = zero_out(positive_text)
{% elif flags.ideogram %}
    negative_text = {vector = tensor::vector([1])}
{% else %}
{% if flags.encode_negative %}
    negative_text = encode_prompt(text, {{negative_prompt_input}}, width = width, height = height{{negative_prompt_options}})
{% else %}
    negative_text = positive_text
{% endif %}
{% endif %}
    positive = positive_text
{% if flags.sdxl_zero %}
    negative = sdxl_zero_text(negative_text)
{% else %}
    negative = negative_text
{% endif %}
{% if flags.control_image_guidance %}
    image_unconditional_concat = tensor::zeros_like(base)
{% endif %}
{% include "image_predictors" %}
{% if flags.custom_sigmas %}
    full_sigmas = tensor::vector(custom_sigmas, dtype = "f32")
{% else %}
    full_sigmas = make_sigmas({{schedule_predictor}}, latent = base, steps = steps, scheduler = scheduler{{schedule_options}})
{% endif %}
{% if flags.has_init %}
    sigmas = slice_sigmas_by_strength(full_sigmas, strength)
{% else %}
    sigmas = full_sigmas
{% endif %}
    rng = make_rng(rng_type, seed = seed)
{% if flags.shared_rng %}
    sampler_rng = rng
{% else %}
    sampler_rng = make_rng(sampler_rng_type, seed = seed)
{% endif %}
{% if flags.hidream_o1 %}
    start = add_noise(guided, base, tensor::mul(tensor::randn_like(base, rng = rng), eta), sigma = sigmas[0])
{% else %}
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
{% endif %}
    latent = sample(start, sigmas, predict = guided, method = method, rng = sampler_rng, eta = eta{{sample_options}})
{% if flags.hires %}
{% include "image_hires" %}
{% endif %}
    image = vae_decode(vae, {{to_vae}}(vae, {{result_latent}}){{vae_run_options}})
    return {image = image, latent = {{result_latent}}}
}
)SD_DGL"},
{"image_edit", R"SD_DGL(# version: 0.0.0

var {
{{variables}}
}

{% include "image_helpers" %}

fn main({{inputs}}) {
    base_model = {{model_loader}}(model_path{{model_options}})
    base_text = load_text_encoder(text_path{{text_options}})
    vae = {{vae_loader}}(vae_path{{vae_options}})
{{loras}}
    model = {{patched_model}}
    text = {{patched_text}}
    encode_rng = make_rng(rng_type, seed = seed)
{% if flags.has_init %}
    source = fit_canvas(input_image, width, height, mode = "nearest")
{% if flags.raw_reference %}
    image_base = vae_encode(vae, image::to_f32(source, channels = {{channels}}), rng = encode_rng, posterior = "mode"{{vae_run_options}})
{% else %}
    image_base = {{from_vae}}(vae, vae_encode(vae, image::to_f32(source, channels = {{channels}}), rng = encode_rng{{vae_run_options}}))
{% endif %}
{% else %}
    image_base = tensor::zeros(latent_shape(vae, width = width, height = height))
{% endif %}
    base = image_base
{{references}}
{% if flags.unet_edit %}
{% if flags.references %}
    edit_latent = tensor::interpolate(reference_latent_0, size = tensor::shape(base)[:2])
{% else %}
    edit_latent = tensor::zeros_like(base)
{% endif %}
{% if flags.image_guidance %}
    image_unconditional_concat = tensor::zeros_like(edit_latent)
{% endif %}
{% endif %}
{% if flags.control_image %}
    control_pixels = image::to_f32(fit_canvas(input_control, width, height, mode = "nearest"), channels = 3)
{% if flags.native_control %}
    control_latent = {{from_vae}}(vae, vae_encode(vae, control_pixels, rng = encode_rng{{vae_run_options}}))
{% else %}
    control_model = controlnet::load(control_path{{control_options}})
{% if flags.z_control %}
    control_encoded = {{from_vae}}(vae, vae_encode(vae, control_pixels, rng = encode_rng, posterior = "mode"{{vae_run_options}}))
    control_hint = tensor::pad(control_encoded, [0, 0, 0, 0, 0, 33 - tensor::shape(control_encoded)[2]])
{% endif %}
{% endif %}
{% endif %}
{% if flags.separate_negative_model %}
    negative_model = load_dit(negative_model_path{{model_options}})
{% endif %}
    positive_text = encode_prompt(text, prompt, width = width, height = height{{prompt_options}})
{% if flags.minit2i %}
    negative_text = zero_out(positive_text, fields = ["vector"])
{% elif flags.ming %}
    negative_text = zero_out(positive_text)
{% elif flags.ideogram %}
    negative_text = {vector = tensor::vector([1])}
{% else %}
{% if flags.encode_negative %}
    negative_text = encode_prompt(text, {{negative_prompt_input}}, width = width, height = height{{negative_prompt_options}})
{% else %}
    negative_text = positive_text
{% endif %}
{% endif %}
    positive = positive_text
{% if flags.sdxl_zero %}
    negative = sdxl_zero_text(negative_text)
{% else %}
    negative = negative_text
{% endif %}
{% if flags.control_image_guidance %}
    image_unconditional_concat = tensor::zeros_like(base)
{% endif %}
{% include "image_predictors" %}
{% if flags.custom_sigmas %}
    full_sigmas = tensor::vector(custom_sigmas, dtype = "f32")
{% else %}
    full_sigmas = make_sigmas({{schedule_predictor}}, latent = base, steps = steps, scheduler = scheduler{{schedule_options}})
{% endif %}
{% if flags.has_init %}
    sigmas = slice_sigmas_by_strength(full_sigmas, strength)
{% else %}
    sigmas = full_sigmas
{% endif %}
    rng = make_rng(rng_type, seed = seed)
{% if flags.shared_rng %}
    sampler_rng = rng
{% else %}
    sampler_rng = make_rng(sampler_rng_type, seed = seed)
{% endif %}
{% if flags.hidream_o1 %}
    start = add_noise(guided, base, tensor::mul(tensor::randn_like(base, rng = rng), eta), sigma = sigmas[0])
{% else %}
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
{% endif %}
    latent = sample(start, sigmas, predict = guided, method = method, rng = sampler_rng, eta = eta{{sample_options}})
{% if flags.hires %}
{% include "image_hires" %}
{% endif %}
    image = vae_decode(vae, {{to_vae}}(vae, {{result_latent}}){{vae_run_options}})
    return {image = image, latent = {{result_latent}}}
}
)SD_DGL"},
{"image_h3", R"SD_DGL(# version: 0.0.0

var {
{{variables}}
}

{% include "image_helpers" %}

fn main({{inputs}}) {
    base_model = {{model_loader}}(model_path{{model_options}})
    base_text = load_text_encoder(text_path{{text_options}})
    vae = {{vae_loader}}(vae_path{{vae_options}})
{{loras}}
    model = {{patched_model}}
    text = {{patched_text}}
    encode_rng = make_rng(rng_type, seed = seed)
{% if flags.has_init %}
    source = fit_canvas(input_image, width, height, mode = "nearest")
    image_encoded = {{from_vae}}(vae, vae_encode(vae, image::to_f32(source, channels = {{channels}}), rng = encode_rng{{vae_run_options}}))
    image_base = tensor::reshape(image_encoded, latent_shape(vae, width = width, height = height))
{% else %}
    image_base = tensor::zeros(latent_shape(vae, width = width, height = height))
{% endif %}
{% if flags.ph3 %}
    image_shape = tensor::shape(image_base)
    image_video = tensor::unsqueeze(image_base, axis = 2)
    audio_channels = math::ceil_div(128, image_shape[0] * image_shape[1])
    base = tensor::concat([image_video, tensor::zeros([image_shape[0], image_shape[1], 1, audio_channels, 1])], axis = 3)
{% else %}
    base = tensor::unsqueeze(image_base, axis = 2)
{% endif %}
{{references}}
{% if flags.control_image %}
    control_pixels = image::to_f32(fit_canvas(input_control, width, height, mode = "nearest"), channels = 3)
    control_model = controlnet::load(control_path{{control_options}})
{% endif %}
{% if flags.mask_stage %}
{% if flags.has_mask %}
    mask_pixels = tensor::threshold(image::to_f32(fit_canvas(tensor::grayscale(input_mask, axis = 0), width, height, mode = "nearest_exact")), threshold = 0.5)
{% else %}
    mask_pixels = tensor::full([width, height, 1, 1], 1)
{% endif %}
    base_shape = tensor::shape(base)
    mask_scale = [math::floor(width / base_shape[0]), math::floor(height / base_shape[1])]
    mask_latent = tensor::max_pool2d(mask_pixels, kernel = mask_scale, stride = mask_scale)
{% endif %}
    positive_text = encode_prompt(text, prompt, width = width, height = height{{prompt_options}})
{% if flags.encode_negative %}
    negative_text = encode_prompt(text, {{negative_prompt_input}}, width = width, height = height{{negative_prompt_options}})
{% else %}
    negative_text = positive_text
{% endif %}
    positive = positive_text
    negative = negative_text
{% if flags.controlnet %}
    controlled_positive = controlnet::apply(positive, control_model, {{control_hint}}, strength = control_strength, type = {{control_type}})
    controlled_negative = controlnet::apply(negative, control_model, {{control_hint}}, strength = control_strength, type = {{control_type}})
{% endif %}
    pos = predictor(model, {{positive_condition}}{{predictor_options}})
    neg = predictor({{negative_model}}, {{negative_condition}}{{negative_predictor_options}})
    guided = {{guidance_function}}(pos, neg, scale = cfg_scale{{guidance_options}})
{% if flags.custom_sigmas %}
    full_sigmas = tensor::vector(custom_sigmas, dtype = "f32")
{% else %}
    full_sigmas = make_sigmas({{schedule_predictor}}, latent = base, steps = steps, scheduler = scheduler{{schedule_options}})
{% endif %}
{% if flags.has_init %}
    sigmas = slice_sigmas_by_strength(full_sigmas, strength)
{% else %}
    sigmas = full_sigmas
{% endif %}
    rng = make_rng(rng_type, seed = seed)
{% if flags.shared_rng %}
    sampler_rng = rng
{% else %}
    sampler_rng = make_rng(sampler_rng_type, seed = seed)
{% endif %}
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = guided, method = method, rng = sampler_rng, eta = eta{{sample_options}})
{% if flags.hires %}
{% include "image_hires" %}
{% endif %}
{% if flags.ph3 %}
    image = vae_decode(vae, dit_to_vae_latents(vae, {{result_latent}}[:, :, :, :24]){{vae_run_options}})
{% else %}
    image = vae_decode(vae, dit_to_vae_latents(vae, {{result_latent}}){{vae_run_options}})
{% endif %}
    return {image = image, latent = {{result_latent}}}
}
)SD_DGL"},
{"image_helpers", R"SD_DGL({% if flags.sdxl_zero %}
fn sdxl_zero_text(cond) {
    zeroed = zero_out(cond, fields = ["crossattn"])
    pooled_zeros = tensor::zeros_like(cond.vector[:1280])
    adm = tensor::replace_slice(cond.vector, pooled_zeros, axis = 0, start = 0)
    return {crossattn = zeroed.crossattn, vector = adm}
}

{% endif %}
fn fit_canvas(input, width, height, mode) {
    shape = tensor::shape(input)
    crop_width = math::min(shape[1], math::floor(shape[2] * width / height))
    crop_height = math::min(shape[2], math::floor(shape[1] * height / width))
    start = [math::floor((shape[1] - crop_width) / 2), math::floor((shape[2] - crop_height) / 2)]
    cropped = tensor::crop(input, axes = [1, 2], start = start, size = [crop_width, crop_height])
    return tensor::interpolate(cropped, size = [width, height], axes = [1, 2], mode = mode)
}

fn slice_sigmas_by_strength(sigmas, strength) {
    steps = tensor::numel(sigmas) - 1
    retained = math::min(math::floor(steps * strength) + 1, steps)
    return sigmas[steps - retained:]
}

{% if flags.layered %}
fn decode_layer(index, args) {
    latent = args.latent[:, :, index]
    return vae_decode(args.vae, dit_to_vae_latents(args.vae, latent){{vae_run_options}})
}
{% if flags.hires %}
{% if flags.hires_pixels %}
fn upscale_layer(index, args) {
    latent = args.latent[:, :, index]
    image = vae_decode(args.vae, dit_to_vae_latents(args.vae, latent), dtype = "f32"{{vae_run_options}})
{% if flags.hires_model %}
    upscaled = upscale(args.upscaler, image::to_u8(image))
    pixels = image::to_f32(tensor::interpolate(upscaled, size = args.size, axes = [1, 2], mode = args.mode))
{% else %}
    pixels = tensor::interpolate(image, size = args.size, mode = args.mode)
{% endif %}
    encoded = vae_to_dit_latents(args.vae, vae_encode(args.vae, pixels, rng = args.rng{{vae_run_options}}))
    return tensor::unsqueeze(encoded, axis = 2)
}
{% endif %}
{% endif %}
{% endif %}
{% if flags.h3_reference_noise %}
fn h3_image_reference_noise(latent, seed) {
    shape = tensor::shape(latent)
    patches = tensor::zeros([2, 2, shape[-2], math::floor(shape[0] / 2), math::floor(shape[1] / 2)])
    rng = make_rng("cpu", seed = seed)
    noise = tensor::reshape(tensor::permute(tensor::randn_like(patches, rng = rng), [0, 3, 1, 4, 2]), shape)
    return tensor::lerp(latent, noise, 0.001)
}
{% endif %}
)SD_DGL"},
{"image_hires", R"SD_DGL(    hires_rng = make_rng(rng_type, seed = seed)
{% if flags.shared_rng %}
    hires_sampler_rng = hires_rng
{% else %}
    hires_sampler_rng = make_rng(sampler_rng_type, seed = seed)
{% endif %}
{% if flags.ph3 %}
    hires_source = latent[:, :, :, :24]
{% else %}
    hires_source = latent
{% endif %}
{% if flags.hires_pixels %}
{% if flags.layered %}
{% if flags.hires_model %}
    hires_upscaler = load_upscaler(hires_model_path{{hires_model_options}})
    hires_layers = map(tensor::to_list(tensor::arange(0, layers)), process = upscale_layer, args = {vae = vae, latent = latent, rng = hires_rng, upscaler = hires_upscaler, size = [hires_target_width, hires_target_height], mode = hires_mode})
{% else %}
    hires_layers = map(tensor::to_list(tensor::arange(0, layers)), process = upscale_layer, args = {vae = vae, latent = latent, rng = hires_rng, size = [hires_target_width, hires_target_height], mode = hires_mode})
{% endif %}
    hires_image_base = tensor::concat(hires_layers, axis = 2)
{% else %}
{% if flags.hires_pixel_model %}
    hires_pixels = tensor::clamp(tensor::affine(hires_source, scale = 0.5, offset = 0.5), 0, 1)
{% elif flags.hires_sefi %}
    hires_pixels = vae_decode(vae, {{to_vae}}(vae, hires_source[:, :, 16:144]), dtype = "f32"{{vae_run_options}})
{% else %}
    hires_pixels = vae_decode(vae, {{to_vae}}(vae, hires_source), dtype = "f32"{{vae_run_options}})
{% endif %}
{% if flags.hires_model %}
    hires_upscaler = load_upscaler(hires_model_path{{hires_model_options}})
    hires_upscaled = upscale(hires_upscaler, image::to_u8(hires_pixels))
    hires_resized = image::to_f32(tensor::interpolate(hires_upscaled, size = [hires_target_width, hires_target_height], axes = [1, 2], mode = hires_mode), channels = {{channels}})
{% else %}
    hires_resized = tensor::interpolate(hires_pixels, size = [hires_target_width, hires_target_height], mode = hires_mode)
{% endif %}
{% if flags.hires_pixel_model %}
    hires_image_base = tensor::affine(hires_resized, scale = 2, offset = -1)
{% else %}
    hires_encoded = {{from_vae}}(vae, vae_encode(vae, hires_resized, rng = hires_rng{{vae_run_options}}))
{% if flags.hires_h3_image %}
    hires_image_base = tensor::reshape(hires_encoded, [math::floor(hires_target_width / hires_vae_scale), math::floor(hires_target_height / hires_vae_scale), 1, 24, 1])
{% elif flags.hires_sefi %}
    hires_image_base = tensor::concat([tensor::interpolate(latent[:, :, :16], size = [math::floor(hires_target_width / hires_vae_scale), math::floor(hires_target_height / hires_vae_scale)]), hires_encoded], axis = 2)
{% else %}
    hires_image_base = hires_encoded
{% endif %}
{% endif %}
{% endif %}
{% else %}
    hires_image_base = tensor::interpolate(hires_source, size = [math::floor(hires_target_width / hires_vae_scale), math::floor(hires_target_height / hires_vae_scale)], mode = hires_mode, antialias = hires_antialias)
{% endif %}
{% if flags.ph3 %}
    hires_shape = tensor::shape(hires_image_base)
    hires_audio = tensor::reshape(latent[:, :, :, 24:], [tensor::numel(latent[:, :, :, 24:])])[:128]
    hires_audio_channels = math::ceil_div(128, hires_shape[0] * hires_shape[1])
    hires_base = tensor::concat([hires_image_base, tensor::reshape(tensor::pad(hires_audio, [0, hires_shape[0] * hires_shape[1] * hires_audio_channels - 128]), [hires_shape[0], hires_shape[1], 1, hires_audio_channels, 1])], axis = 3)
{% else %}
    hires_base = hires_image_base
{% endif %}
{% if flags.mask_stage %}
    hires_mask = tensor::interpolate({{hires_mask}}, size = tensor::shape(hires_base)[:2], mode = "nearest_max")
{% elif flags.has_mask %}
    hires_mask = tensor::interpolate({{hires_mask}}, size = tensor::shape(hires_base)[:2], mode = "nearest_max")
{% endif %}
{% if flags.hires_rebuild %}
{% if flags.inpaint_model %}
    hires_inpaint_condition = tensor::interpolate(inpaint_condition, size = tensor::shape(hires_base)[:2])
{% elif flags.unet_edit %}
    hires_edit_latent = tensor::interpolate(edit_latent, size = tensor::shape(hires_base)[:2])
{% elif flags.native_control %}
{% if flags.control_image %}
    hires_control_pixels = image::to_f32(fit_canvas(input_control, hires_target_width, hires_target_height, mode = "nearest"), channels = 3)
    hires_control_latent = {{from_vae}}(vae, vae_encode(vae, hires_control_pixels, rng = hires_rng{{vae_run_options}}))
{% else %}
    hires_control_latent = tensor::zeros_like(hires_base)
{% endif %}
{% endif %}
{% if flags.z_control %}
    hires_control_pixels = image::to_f32(fit_canvas(input_control, hires_target_width, hires_target_height, mode = "nearest"), channels = 3)
    hires_control_encoded = {{from_vae}}(vae, vae_encode(vae, hires_control_pixels, rng = hires_rng, posterior = "mode"{{vae_run_options}}))
    hires_control_hint = tensor::pad(hires_control_encoded, [0, 0, 0, 0, 0, 33 - tensor::shape(hires_control_encoded)[2]])
    hires_controlled_positive = controlnet::apply(positive, control_model, hires_control_hint, strength = control_strength, type = {{control_type}})
    hires_controlled_negative = controlnet::apply(negative, control_model, hires_control_hint, strength = control_strength, type = {{control_type}})
{% endif %}
{% if flags.image_guidance %}
{% if flags.reference_image_guidance %}
{% if flags.z_control %}
    hires_controlled_unconditional = controlnet::apply(unconditional_text, control_model, hires_control_hint, strength = control_strength, type = {{control_type}})
{% endif %}
{% else %}
    hires_image_unconditional_concat = tensor::interpolate(image_unconditional_concat, size = tensor::shape(hires_base)[:2])
{% endif %}
{% endif %}
    hires_pos = predictor(model, {{hires_positive_condition}}{{hires_predictor_options}})
    hires_neg = predictor({{negative_model}}, {{hires_negative_condition}}{{hires_negative_predictor_options}})
{% if flags.image_guidance %}
    hires_image_only = predictor(model, {{hires_image_only_condition}}{{hires_image_only_options}})
{% endif %}
    hires_guided = {{guidance_function}}(hires_pos, hires_neg, scale = cfg_scale{{hires_guidance_options}})
{% endif %}
{% if flags.hires_custom_sigmas %}
    hires_sigmas = tensor::vector(hires_custom_sigmas, dtype = "f32")
{% elif flags.hires_sefi %}
    hires_schedule = sefi::make_sigmas(steps = hires_scheduler_steps{{sefi_schedule_options}})
    hires_sigmas = hires_schedule.sigmas[-(hires_steps + 1):]
{% else %}
    hires_schedule = make_sigmas({{hires_schedule_predictor}}, latent = hires_base, steps = hires_scheduler_steps, scheduler = scheduler{{schedule_options}})
    hires_sigmas = hires_schedule[-(hires_steps + 1):]
{% endif %}
{% if flags.hidream_o1 %}
    hires_start = add_noise({{hires_schedule_predictor}}, hires_base, tensor::mul(tensor::randn_like(hires_base, rng = hires_rng), eta), sigma = hires_sigmas[0])
{% else %}
    hires_start = add_noise({{hires_schedule_predictor}}, hires_base, tensor::randn_like(hires_base, rng = hires_rng), sigma = hires_sigmas[0])
{% endif %}
{% if flags.hires_sefi %}
{% if flags.hires_custom_sigmas %}
    hires_semantic_schedule = sefi::make_sigmas(steps = tensor::numel(hires_sigmas) - 1{{sefi_schedule_options}})
    hires_semantic_sigmas = hires_semantic_schedule.semantic_sigmas
{% else %}
    hires_semantic_sigmas = hires_schedule.semantic_sigmas[-(hires_steps + 1):]
{% endif %}
    hires_latent = sefi::sample(hires_start, hires_sigmas, semantic_sigmas = hires_semantic_sigmas, predict = {{hires_schedule_predictor}}, method = method, rng = hires_sampler_rng, eta = eta{{hires_sample_options}})
{% else %}
    hires_latent = sample(hires_start, hires_sigmas, predict = {{hires_schedule_predictor}}, method = method, rng = hires_sampler_rng, eta = eta{{hires_sample_options}})
{% endif %}
)SD_DGL"},
{"image_inpaint", R"SD_DGL(# version: 0.0.0

var {
{{variables}}
}

{% include "image_helpers" %}

fn main({{inputs}}) {
    base_model = {{model_loader}}(model_path{{model_options}})
    base_text = load_text_encoder(text_path{{text_options}})
    vae = {{vae_loader}}(vae_path{{vae_options}})
{{loras}}
    model = {{patched_model}}
    text = {{patched_text}}
    encode_rng = make_rng(rng_type, seed = seed)
{% if flags.has_init %}
    source = fit_canvas(input_image, width, height, mode = "nearest")
    image_base = {{from_vae}}(vae, vae_encode(vae, image::to_f32(source, channels = {{channels}}), rng = encode_rng{{vae_run_options}}))
{% else %}
    image_base = tensor::zeros(latent_shape(vae, width = width, height = height))
{% endif %}
    base = image_base
{{references}}
{% if flags.unet_edit %}
{% if flags.references %}
    edit_latent = tensor::interpolate(reference_latent_0, size = tensor::shape(base)[:2])
{% else %}
    edit_latent = tensor::zeros_like(base)
{% endif %}
{% if flags.image_guidance %}
    image_unconditional_concat = tensor::zeros_like(edit_latent)
{% endif %}
{% endif %}
{% if flags.control_image %}
    control_pixels = image::to_f32(fit_canvas(input_control, width, height, mode = "nearest"), channels = 3)
{% if flags.native_control %}
    control_latent = {{from_vae}}(vae, vae_encode(vae, control_pixels, rng = encode_rng{{vae_run_options}}))
{% else %}
    control_model = controlnet::load(control_path{{control_options}})
{% if flags.z_control %}
    control_encoded = {{from_vae}}(vae, vae_encode(vae, control_pixels, rng = encode_rng, posterior = "mode"{{vae_run_options}}))
    control_hint = tensor::pad(control_encoded, [0, 0, 0, 0, 0, 33 - tensor::shape(control_encoded)[2]])
{% endif %}
{% endif %}
{% endif %}
{% if flags.mask_stage %}
{% if flags.has_mask %}
    mask_pixels = tensor::threshold(image::to_f32(fit_canvas(tensor::grayscale(input_mask, axis = 0), width, height, mode = "nearest_exact")), threshold = 0.5)
{% else %}
    mask_pixels = tensor::full([width, height, 1, 1], 1)
{% endif %}
    base_shape = tensor::shape(base)
    mask_scale = [math::floor(width / base_shape[0]), math::floor(height / base_shape[1])]
    mask_latent = tensor::max_pool2d(mask_pixels, kernel = mask_scale, stride = mask_scale)
{% if flags.inpaint_model %}
{% if flags.flex %}
    masked_latent = tensor::mul(base, tensor::affine(mask_latent, scale = -1, offset = 1))
{% elif flags.has_init %}
    masked_pixels = tensor::lerp(image::to_f32(source, channels = {{channels}}), 0.5, mask_pixels)
    masked_latent = {{from_vae}}(vae, vae_encode(vae, masked_pixels, rng = encode_rng{{vae_run_options}}))
{% else %}
    masked_latent = tensor::zeros_like(base)
{% endif %}
{% if flags.flux_fill %}
    mask_grid = tensor::reshape(mask_pixels, [mask_scale[0], base_shape[0], mask_scale[1], base_shape[1]])
    mask_channels = tensor::reshape(tensor::permute(mask_grid, [1, 3, 0, 2]), [base_shape[0], base_shape[1], mask_scale[0] * mask_scale[1], 1])
    inpaint_condition = tensor::concat([masked_latent, mask_channels], axis = 2)
{% if flags.image_guidance %}
    image_unconditional_concat = tensor::concat([tensor::zeros_like(masked_latent), mask_channels], axis = 2)
{% endif %}
{% elif flags.flex %}
{% if flags.control_image %}
    inpaint_condition = tensor::concat([masked_latent, mask_latent, control_latent], axis = 2)
{% if flags.image_guidance %}
    image_unconditional_concat = tensor::concat([tensor::zeros_like(masked_latent), mask_latent, tensor::zeros_like(masked_latent)], axis = 2)
{% endif %}
{% else %}
    inpaint_condition = tensor::concat([masked_latent, mask_latent, tensor::zeros_like(base)], axis = 2)
{% if flags.image_guidance %}
    image_unconditional_concat = tensor::concat([tensor::zeros_like(masked_latent), mask_latent, tensor::zeros_like(masked_latent)], axis = 2)
{% endif %}
{% endif %}
{% else %}
    inpaint_condition = tensor::concat([mask_latent, masked_latent], axis = 2)
{% if flags.image_guidance %}
    image_unconditional_concat = tensor::concat([mask_latent, tensor::zeros_like(masked_latent)], axis = 2)
{% endif %}
{% endif %}
    denoise_mask = tensor::max_pool2d(mask_latent, kernel = [3, 3], padding_before = [1, 1], padding_after = [1, 1])
{% endif %}
{% endif %}
{% if flags.separate_negative_model %}
    negative_model = load_dit(negative_model_path{{model_options}})
{% endif %}
    positive_text = encode_prompt(text, prompt, width = width, height = height{{prompt_options}})
{% if flags.minit2i %}
    negative_text = zero_out(positive_text, fields = ["vector"])
{% elif flags.ming %}
    negative_text = zero_out(positive_text)
{% elif flags.ideogram %}
    negative_text = {vector = tensor::vector([1])}
{% else %}
{% if flags.encode_negative %}
    negative_text = encode_prompt(text, {{negative_prompt_input}}, width = width, height = height{{negative_prompt_options}})
{% else %}
    negative_text = positive_text
{% endif %}
{% endif %}
    positive = positive_text
{% if flags.sdxl_zero %}
    negative = sdxl_zero_text(negative_text)
{% else %}
    negative = negative_text
{% endif %}
{% if flags.control_image_guidance %}
    image_unconditional_concat = tensor::zeros_like(base)
{% endif %}
{% include "image_predictors" %}
{% if flags.custom_sigmas %}
    full_sigmas = tensor::vector(custom_sigmas, dtype = "f32")
{% else %}
    full_sigmas = make_sigmas({{schedule_predictor}}, latent = base, steps = steps, scheduler = scheduler{{schedule_options}})
{% endif %}
{% if flags.has_init %}
    sigmas = slice_sigmas_by_strength(full_sigmas, strength)
{% else %}
    sigmas = full_sigmas
{% endif %}
    rng = make_rng(rng_type, seed = seed)
{% if flags.shared_rng %}
    sampler_rng = rng
{% else %}
    sampler_rng = make_rng(sampler_rng_type, seed = seed)
{% endif %}
{% if flags.hidream_o1 %}
    start = add_noise(guided, base, tensor::mul(tensor::randn_like(base, rng = rng), eta), sigma = sigmas[0])
{% else %}
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
{% endif %}
    latent = sample(start, sigmas, predict = guided, method = method, rng = sampler_rng, eta = eta{{sample_options}})
{% if flags.hires %}
{% include "image_hires" %}
{% endif %}
    image = vae_decode(vae, {{to_vae}}(vae, {{result_latent}}){{vae_run_options}})
    return {image = image, latent = {{result_latent}}}
}
)SD_DGL"},
{"image_layered", R"SD_DGL(# version: 0.0.0

var {
{{variables}}
}

{% include "image_helpers" %}

fn main({{inputs}}) {
    base_model = {{model_loader}}(model_path{{model_options}})
    base_text = load_text_encoder(text_path{{text_options}})
    vae = {{vae_loader}}(vae_path{{vae_options}})
{{loras}}
    model = {{patched_model}}
    text = {{patched_text}}
    encode_rng = make_rng(rng_type, seed = seed)
    image_shape = latent_shape(vae, width = width, height = height)
    base = tensor::zeros([image_shape[0], image_shape[1], layers, image_shape[2], image_shape[3]])
{{references}}
{% if flags.control_image %}
    control_pixels = image::to_f32(fit_canvas(input_control, width, height, mode = "nearest"), channels = 3)
    control_model = controlnet::load(control_path{{control_options}})
{% endif %}
    positive_text = encode_prompt(text, prompt, width = width, height = height{{prompt_options}})
{% if flags.encode_negative %}
    negative_text = encode_prompt(text, {{negative_prompt_input}}, width = width, height = height{{negative_prompt_options}})
{% else %}
    negative_text = positive_text
{% endif %}
    positive = positive_text
    negative = negative_text
{% include "image_predictors" %}
{% if flags.custom_sigmas %}
    full_sigmas = tensor::vector(custom_sigmas, dtype = "f32")
{% else %}
    full_sigmas = make_sigmas({{schedule_predictor}}, latent = base, steps = steps, scheduler = scheduler{{schedule_options}})
{% endif %}
    sigmas = full_sigmas
    rng = make_rng(rng_type, seed = seed)
{% if flags.shared_rng %}
    sampler_rng = rng
{% else %}
    sampler_rng = make_rng(sampler_rng_type, seed = seed)
{% endif %}
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = guided, method = method, rng = sampler_rng, eta = eta{{sample_options}})
{% if flags.hires %}
{% include "image_hires" %}
{% endif %}
    image = map(tensor::to_list(tensor::arange(0, layers)), process = decode_layer, args = {vae = vae, latent = {{result_latent}}})
    return {image = image, latent = {{result_latent}}}
}
)SD_DGL"},
{"image_pixel", R"SD_DGL(# version: 0.0.0

var {
{{variables}}
}

{% include "image_helpers" %}

fn main({{inputs}}) {
    base_model = {{model_loader}}(model_path{{model_options}})
    base_text = load_text_encoder(text_path{{text_options}})
    vae = {{vae_loader}}(vae_path{{vae_options}})
{{loras}}
    model = {{patched_model}}
    text = {{patched_text}}
    encode_rng = make_rng(rng_type, seed = seed)
{% if flags.has_init %}
    source = image::to_f32(fit_canvas(input_image, width, height, mode = "nearest"), channels = {{channels}})
    base = tensor::affine(source, scale = 2, offset = -1)
{% else %}
    base = tensor::zeros([width, height, {{channels}}, 1])
{% endif %}
{{references}}
{% if flags.has_mask %}
    mask_pixels = tensor::threshold(image::to_f32(fit_canvas(tensor::grayscale(input_mask, axis = 0), width, height, mode = "nearest_exact")), threshold = 0.5)
    mask_latent = mask_pixels
{% endif %}
    positive_text = encode_prompt(text, prompt, width = width, height = height{{prompt_options}})
{% if flags.minit2i %}
    negative_text = zero_out(positive_text, fields = ["vector"])
{% else %}
{% if flags.encode_negative %}
    negative_text = encode_prompt(text, {{negative_prompt_input}}, width = width, height = height{{negative_prompt_options}})
{% else %}
    negative_text = positive_text
{% endif %}
{% endif %}
    pos = predictor(model, positive_text{{predictor_options}})
    neg = predictor(model, negative_text{{negative_predictor_options}})
    guided = {{guidance_function}}(pos, neg, scale = cfg_scale{{guidance_options}})
{% if flags.custom_sigmas %}
    full_sigmas = tensor::vector(custom_sigmas, dtype = "f32")
{% else %}
    full_sigmas = make_sigmas({{schedule_predictor}}, latent = base, steps = steps, scheduler = scheduler{{schedule_options}})
{% endif %}
{% if flags.has_init %}
    sigmas = slice_sigmas_by_strength(full_sigmas, strength)
{% else %}
    sigmas = full_sigmas
{% endif %}
    rng = make_rng(rng_type, seed = seed)
{% if flags.shared_rng %}
    sampler_rng = rng
{% else %}
    sampler_rng = make_rng(sampler_rng_type, seed = seed)
{% endif %}
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = guided, method = method, rng = sampler_rng, eta = eta{{sample_options}})
{% if flags.hires %}
{% include "image_hires" %}
{% endif %}
    pixels = tensor::clamp(tensor::affine({{result_latent}}, scale = 0.5, offset = 0.5), 0, 1)
    return {image = image::to_u8(pixels), latent = {{result_latent}}}
}
)SD_DGL"},
{"image_predictors", R"SD_DGL({% if flags.reference_image_guidance %}
    unconditional_text = encode_prompt(text, {{negative_prompt_input}}, width = width, height = height{{unconditional_prompt_options}})
{% endif %}
{% if flags.controlnet %}
    controlled_positive = controlnet::apply(positive, control_model, {{control_hint}}, strength = control_strength, type = {{control_type}})
    controlled_negative = controlnet::apply(negative, control_model, {{control_hint}}, strength = control_strength, type = {{control_type}})
{% if flags.reference_image_guidance %}
    controlled_unconditional = controlnet::apply(unconditional_text, control_model, {{control_hint}}, strength = control_strength, type = {{control_type}})
{% endif %}
{% endif %}
    pos = predictor(model, {{positive_condition}}{{predictor_options}})
    neg = predictor({{negative_model}}, {{negative_condition}}{{negative_predictor_options}})
{% if flags.image_guidance %}
    image_only = predictor(model, {{image_only_condition}}{{image_only_options}})
{% endif %}
    guided = {{guidance_function}}(pos, neg, scale = cfg_scale{{guidance_options}})
)SD_DGL"},
{"image_reference", R"SD_DGL(    {{name}}_original = image::to_f32({{name}}, channels = {{channels}})
{% if center_crop %}
    {{name}}_resized = tensor::interpolate({{name}}_original, size = [{{resize_width}}, {{resize_height}}], mode = "lanczos")
    {{name}}_pixels = tensor::crop({{name}}_resized, axes = [0, 1], start = [{{crop_x}}, {{crop_y}}], size = [{{width}}, {{height}}])
{% else %}
    {{name}}_pixels = tensor::interpolate({{name}}_original, size = [{{width}}, {{height}}], mode = {{mode}})
{% endif %}
{% if encode %}
{% if flags.raw_reference %}
    {{latent}} = vae_encode(vae, {{name}}_pixels, rng = encode_rng, posterior = "mode"{{vae_run_options}})
{% elif augment %}
    {{latent}}_raw = vae_to_dit_latents(vae, vae_encode(vae, {{name}}_pixels, rng = encode_rng{{vae_run_options}}))
    {{latent}} = h3_image_reference_noise({{latent}}_raw, seed)
{% else %}
    {{latent}} = vae_to_dit_latents(vae, vae_encode(vae, {{name}}_pixels, rng = encode_rng{{vae_run_options}}))
{% endif %}
{% endif %}
)SD_DGL"},
{"image_sefi", R"SD_DGL(# version: 0.0.0

var {
{{variables}}
}

{% include "image_helpers" %}

fn main({{inputs}}) {
    base_model = {{model_loader}}(model_path{{model_options}})
    base_text = load_text_encoder(text_path{{text_options}})
    vae = {{vae_loader}}(vae_path{{vae_options}})
{{loras}}
    model = {{patched_model}}
    text = {{patched_text}}
    encode_rng = make_rng(rng_type, seed = seed)
{% if flags.has_init %}
    source = fit_canvas(input_image, width, height, mode = "nearest")
    image_base = {{from_vae}}(vae, vae_encode(vae, image::to_f32(source, channels = {{channels}}), rng = encode_rng{{vae_run_options}}))
    base = tensor::pad(image_base, [0, 0, 0, 0, 16, 0])
{% else %}
    base = tensor::zeros(latent_shape(vae, width = width, height = height))
{% endif %}
{{references}}
{% if flags.control_image %}
    control_pixels = image::to_f32(fit_canvas(input_control, width, height, mode = "nearest"), channels = 3)
    control_model = controlnet::load(control_path{{control_options}})
{% endif %}
{% if flags.mask_stage %}
{% if flags.has_mask %}
    mask_pixels = tensor::threshold(image::to_f32(fit_canvas(tensor::grayscale(input_mask, axis = 0), width, height, mode = "nearest_exact")), threshold = 0.5)
{% else %}
    mask_pixels = tensor::full([width, height, 1, 1], 1)
{% endif %}
    base_shape = tensor::shape(base)
    mask_scale = [math::floor(width / base_shape[0]), math::floor(height / base_shape[1])]
    mask_latent = tensor::max_pool2d(mask_pixels, kernel = mask_scale, stride = mask_scale)
{% endif %}
    positive_text = encode_prompt(text, prompt, width = width, height = height{{prompt_options}})
{% if flags.encode_negative %}
    negative_text = encode_prompt(text, {{negative_prompt_input}}, width = width, height = height{{negative_prompt_options}})
{% else %}
    negative_text = positive_text
{% endif %}
    positive = positive_text
    negative = negative_text
{% if flags.controlnet %}
    controlled_positive = controlnet::apply(positive, control_model, {{control_hint}}, strength = control_strength, type = {{control_type}})
    controlled_negative = controlnet::apply(negative, control_model, {{control_hint}}, strength = control_strength, type = {{control_type}})
{% endif %}
    pos = predictor(model, {{positive_condition}}{{predictor_options}})
    neg = predictor({{negative_model}}, {{negative_condition}}{{negative_predictor_options}})
    guided = {{guidance_function}}(pos, neg, scale = cfg_scale{{guidance_options}})
{% if flags.custom_sigmas %}
    full_sigmas = tensor::vector(custom_sigmas, dtype = "f32")
    dual_schedule = sefi::make_sigmas(steps = tensor::numel(full_sigmas) - 1{{sefi_schedule_options}})
{% else %}
    dual_schedule = sefi::make_sigmas(steps = steps{{sefi_schedule_options}})
    full_sigmas = dual_schedule.sigmas
{% endif %}
{% if flags.has_init %}
    sigmas = slice_sigmas_by_strength(full_sigmas, strength)
    semantic_sigmas = dual_schedule.semantic_sigmas[-tensor::numel(sigmas):]
{% else %}
    sigmas = full_sigmas
    semantic_sigmas = dual_schedule.semantic_sigmas
{% endif %}
    rng = make_rng(rng_type, seed = seed)
{% if flags.shared_rng %}
    sampler_rng = rng
{% else %}
    sampler_rng = make_rng(sampler_rng_type, seed = seed)
{% endif %}
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sefi::sample(start, sigmas, predict = guided, semantic_sigmas = semantic_sigmas, method = method, rng = sampler_rng, eta = eta{{sample_options}})
{% if flags.hires %}
{% include "image_hires" %}
{% endif %}
    image = vae_decode(vae, dit_to_vae_latents(vae, {{result_latent}}[:, :, 16:144]){{vae_run_options}})
    return {image = image, latent = {{result_latent}}}
}
)SD_DGL"},
{"lora", R"SD_DGL(    {{name}} = load_lora({{path|literal}})
{% if diffusion %}
    {{model_result}} = apply_lora({{model_source}}, {{name}}, weight = {{weight}}, mode = {{mode|literal}})
{% endif %}
{% if conditioning %}
    {{text_result}} = apply_lora({{text_source}}, {{name}}, weight = {{weight}}, mode = {{mode|literal}})
{% endif %}
)SD_DGL"},
{"upscale", R"SD_DGL(# version: 0.0.0

var {
    model_path = {{model_path}}
    tile_size = {{tile_size}}
    repeats = {{repeats}}
}

fn enlarge(image, index, model) {
    return upscale(model, image)
}

fn main(input_image) {
    model = load_upscaler(model_path{{loader_options}}, tile_size = tile_size)
    image = fold(tensor::to_list(tensor::arange(0, repeats)), input_image, process = enlarge, model = model)
    return {image = image}
}
)SD_DGL"},
{"video_h3", R"SD_DGL(# version: 0.0.0

var {
{{variables}}
}

{% include "video_helpers" %}

fn main({{inputs}}) {
    base_model = load_dit(model_path{{model_options}})
    base_text = load_text_encoder(text_path{{text_options}})
    vae = {{vae_loader}}(vae_path{{vae_options}})
{{loras}}
    model = {{patched_model}}
    text = {{patched_text}}
    encode_rng = make_rng(rng_type, seed = seed)
    video_base = tensor::zeros(latent_shape(vae, width = width, height = height, frames = frames))
{% if flags.first %}
    first_frame_pixels = tensor::unsqueeze(image::to_f32(fit_canvas(first_frame, width, height, mode = "nearest"), channels = 3), axis = 2)
{% endif %}
{% if flags.last %}
    last_frame_pixels = tensor::unsqueeze(image::to_f32(fit_canvas(last_frame, width, height, mode = "nearest"), channels = 3), axis = 2)
{% endif %}
{% if flags.decode_audio %}
    audio_vae = load_audio_vae(audio_vae_path{{audio_vae_options}})
    audio_shape = audio_latent_shape(audio_vae, frames = frames, fps = fps)
{% else %}
    audio_shape = empty_audio_shape
{% endif %}
    base = pack_av(video_base, tensor::zeros(audio_shape), audio_scale = audio_scale)
{{references}}
    positive_text = encode_prompt(text, prompt, width = width, height = height{{prompt_options}})
{% if flags.encode_negative %}
    negative_text = encode_prompt(text, negative_prompt, width = width, height = height{{negative_prompt_options}})
{% else %}
    negative_text = positive_text
{% endif %}
{% if flags.vision %}
    positive = {crossattn = positive_text.crossattn, vector = vision_condition}
    negative = {crossattn = negative_text.crossattn, vector = vision_condition}
{% else %}
    positive = positive_text
    negative = negative_text
{% endif %}
    pos = predictor(model, positive{{predictor_options}})
    neg = predictor(model, negative{{negative_predictor_options}})
    guided = {{guidance_function}}(pos, neg, scale = cfg_scale{{guidance_options}})
{% if flags.custom_sigmas %}
    sigmas = tensor::vector(custom_sigmas, dtype = "f32")
{% else %}
    sigmas = make_sigmas(guided, latent = base, steps = steps, scheduler = scheduler{{schedule_options}})
{% endif %}
    rng = encode_rng
{% if flags.shared_rng %}
    sampler_rng = rng
{% else %}
    sampler_rng = make_rng(sampler_rng_type, seed = seed)
{% endif %}
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = guided, method = method, rng = sampler_rng, eta = eta{{sample_options}})
{% if flags.hires %}
{% include "video_hires" %}
{% endif %}
    video_latent = {{result_latent}}[:, :, :{{output_video_frames}}, :tensor::shape(video_base)[3]]
    output_frames = vae_decode(vae, dit_to_vae_latents(vae, video_latent){{vae_run_options}})
{% if flags.decode_audio %}
    sound_latent = unpack_audio({{result_latent}}, channels = tensor::shape(video_base)[3], audio_shape = {{output_audio_shape}}, audio_scale = audio_scale)
    decoded_audio = audio_vae_decode(audio_vae, sound_latent)
    max_audio_samples = math::floor(tensor::shape(output_frames)[3] * decoded_audio.sample_rate / fps)
    audio = {samples = decoded_audio.samples[:, :max_audio_samples], sample_rate = decoded_audio.sample_rate}
{% else %}
    audio = {}
{% endif %}
    return {video = {frames = output_frames, fps_num = fps, fps_den = 1}, latent = {{result_latent}}, audio = audio}
}
)SD_DGL"},
{"video_helpers", R"SD_DGL(fn fit_canvas(input, width, height, mode) {
    shape = tensor::shape(input)
    crop_width = math::min(shape[1], math::floor(shape[2] * width / height))
    crop_height = math::min(shape[2], math::floor(shape[1] * height / width))
    start = [math::floor((shape[1] - crop_width) / 2), math::floor((shape[2] - crop_height) / 2)]
    cropped = tensor::crop(input, axes = [1, 2], start = start, size = [crop_width, crop_height])
    return tensor::interpolate(cropped, size = [width, height], axes = [1, 2], mode = mode)
}

fn pack_av(video, audio, audio_scale) {
    shape = tensor::shape(video)
    count = tensor::numel(audio)
    tail_channels = math::ceil_div(count, shape[0] * shape[1] * shape[2])
    tail_shape = [shape[0], shape[1], shape[2], tail_channels, 1]
    flat = tensor::reshape(tensor::mul(audio, audio_scale), [count])
    padded = tensor::pad(flat, [0, math::product(tail_shape) - count])
    return tensor::concat([video, tensor::reshape(padded, tail_shape)], axis = 3)
}

fn unpack_audio(packed, channels, audio_shape, audio_scale) {
    tail = packed[:, :, :, channels:]
    flat = tensor::reshape(tail, [tensor::numel(tail)])
    return tensor::div(tensor::reshape(flat[:math::product(audio_shape)], audio_shape), audio_scale)
}

fn h3_reference_noise(latent, seed) {
    rng = make_rng("cuda", seed = seed)
    return tensor::lerp(latent, tensor::randn_like(latent, rng = rng), 0.001)
}

fn control_frame_pixels(index, args) {
    pixels = image::to_f32(fit_canvas(args.frames[:, :, :, index], args.width, args.height, mode = "nearest"), channels = 3)
    return tensor::unsqueeze(pixels, axis = 2)
}
)SD_DGL"},
{"video_hires", R"SD_DGL(    hires_source = latent[:, :, :tensor::shape(video_base)[2], :tensor::shape(video_base)[3]]
{% if flags.hires_model %}
    hires_upscaler = load_latent_upscaler(hires_model_path{{hires_model_options}})
{% if flags.hires_ltx %}
    hires_upscaled = upscale_latent(hires_upscaler, dit_to_vae_latents(vae, hires_source))
    hires_upscaled_shape = tensor::shape(hires_upscaled)
    hires_video = vae_to_dit_latents(vae, tensor::reshape(hires_upscaled, [hires_upscaled_shape[0], hires_upscaled_shape[1], hires_upscaled_shape[2], hires_upscaled_shape[3], 1]))
{% else %}
    hires_upscaled = upscale_latent(hires_upscaler, hires_source, width = math::floor(hires_target_width / hires_vae_scale), height = math::floor(hires_target_height / hires_vae_scale))
    hires_upscaled_shape = tensor::shape(hires_upscaled)
    hires_video = tensor::reshape(hires_upscaled, [hires_upscaled_shape[0], hires_upscaled_shape[1], hires_upscaled_shape[2], hires_upscaled_shape[3], 1])
{% endif %}
{% else %}
    hires_video = tensor::interpolate(hires_source, size = [math::floor(hires_target_width / hires_vae_scale), math::floor(hires_target_height / hires_vae_scale)], mode = hires_mode, antialias = hires_antialias)
{% endif %}
    hires_video_shape = tensor::shape(hires_video)
    hires_original_audio = unpack_audio(latent, channels = tensor::shape(video_base)[3], audio_shape = audio_shape, audio_scale = audio_scale)
{% if flags.hires_ltx %}
    hires_width = hires_video_shape[0] * hires_vae_scale
    hires_height = hires_video_shape[1] * hires_vae_scale
    hires_frames = (hires_video_shape[2] - 1) * 8 + 1
{% if flags.decode_audio %}
    hires_audio_shape = audio_latent_shape(audio_vae, frames = hires_frames, fps = fps)
{% else %}
    hires_audio_shape = [16, math::ceil(hires_frames * 25 / fps), 8, 1]
{% endif %}
    hires_audio_retained = math::min(audio_shape[1], hires_audio_shape[1])
    hires_audio = tensor::pad(hires_original_audio[:, :hires_audio_retained], [0, 0, 0, hires_audio_shape[1] - hires_audio_retained])
{% if flags.conditioned %}
    hires_video_mask = tensor::full([hires_video_shape[0], hires_video_shape[1], hires_video_shape[2], 1, 1], 1)
{% if flags.first %}
    hires_first_pixels = tensor::unsqueeze(image::to_f32(fit_canvas(first_frame, hires_width, hires_height, mode = "nearest"), channels = 3), axis = 2)
    hires_first_latent = vae_to_dit_latents(vae, vae_encode(vae, hires_first_pixels, rng = encode_rng{{vae_run_options}}))
    hires_first = tensor::replace_slice(hires_video, hires_first_latent, axis = 2, start = 0)
    hires_first_mask = tensor::index_fill(hires_video_mask, axis = 2, indices = [0], value = 0)
{% else %}
    hires_first = hires_video
    hires_first_mask = hires_video_mask
{% endif %}
{% if flags.last %}
    hires_last_pixels = tensor::unsqueeze(image::to_f32(fit_canvas(last_frame, hires_width, hires_height, mode = "nearest"), channels = 3), axis = 2)
    hires_last_latent = vae_to_dit_latents(vae, vae_encode(vae, hires_last_pixels, rng = encode_rng{{vae_run_options}}))
    hires_conditioned = tensor::concat([hires_first, hires_last_latent], axis = 2)
    hires_condition_mask = tensor::concat([hires_first_mask, tensor::zeros([hires_video_shape[0], hires_video_shape[1], tensor::shape(hires_last_latent)[2], 1, 1])], axis = 2)
    hires_positions = ltx::video_positions(hires_first, keyframe_latent_frames = tensor::shape(hires_last_latent)[2], keyframe_frame_index = hires_frames - 1, keyframe_pixel_frames = 1, fps = fps)
{% else %}
    hires_conditioned = hires_first
    hires_condition_mask = hires_first_mask
{% endif %}
    hires_base = pack_av(hires_conditioned, hires_audio, audio_scale = audio_scale)
    hires_packed_shape = tensor::shape(hires_base)
    hires_packed_mask = tensor::concat([tensor::broadcast_to(hires_condition_mask, tensor::shape(hires_conditioned)), tensor::full([hires_packed_shape[0], hires_packed_shape[1], hires_packed_shape[2], hires_packed_shape[3] - hires_video_shape[3], 1], 1)], axis = 3)
{% else %}
    hires_base = pack_av(hires_video, hires_audio, audio_scale = audio_scale)
{% endif %}
    hires_pos = predictor(model, positive{{predictor_core}}, audio_length = hires_audio_shape[1], fps = fps{{hires_positions_option}})
    hires_neg = predictor(model, negative{{predictor_core}}, audio_length = hires_audio_shape[1], fps = fps{{hires_positions_option}})
    hires_guided = {{guidance_function}}(hires_pos, hires_neg, scale = cfg_scale{{guidance_options}})
{% else %}
    hires_audio_shape = audio_shape
    hires_base = pack_av(hires_video, hires_original_audio, audio_scale = audio_scale)
{% endif %}
{% if flags.hires_custom_sigmas %}
    hires_sigmas = tensor::vector(hires_custom_sigmas, dtype = "f32")
{% else %}
    hires_schedule = make_sigmas({{hires_schedule_predictor}}, latent = hires_base, steps = hires_scheduler_steps, scheduler = scheduler{{schedule_options}})
    hires_sigmas = hires_schedule[-(hires_steps + 1):]
{% endif %}
    hires_start = add_noise({{hires_schedule_predictor}}, hires_base, tensor::randn_like(hires_base, rng = rng), sigma = hires_sigmas[0])
    hires_latent = sample(hires_start, hires_sigmas, predict = {{hires_schedule_predictor}}, method = method, rng = sampler_rng, eta = eta{{hires_sample_options}})
)SD_DGL"},
{"video_ltx", R"SD_DGL(# version: 0.0.0

var {
{{variables}}
}

{% include "video_helpers" %}

fn main({{inputs}}) {
    base_model = load_dit(model_path{{model_options}})
    base_text = load_text_encoder(text_path{{text_options}})
    vae = {{vae_loader}}(vae_path{{vae_options}})
{{loras}}
    model = {{patched_model}}
    text = {{patched_text}}
    encode_rng = make_rng(rng_type, seed = seed)
    video_base = tensor::zeros(latent_shape(vae, width = width, height = height, frames = frames))
{% if flags.first %}
    first_frame_pixels = tensor::unsqueeze(image::to_f32(fit_canvas(first_frame, width, height, mode = "nearest"), channels = 3), axis = 2)
{% endif %}
{% if flags.last %}
    last_frame_pixels = tensor::unsqueeze(image::to_f32(fit_canvas(last_frame, width, height, mode = "nearest"), channels = 3), axis = 2)
{% endif %}
    video_shape = tensor::shape(video_base)
{% if flags.conditioned %}
    video_mask = tensor::full([video_shape[0], video_shape[1], video_shape[2], 1, 1], 1)
{% if flags.first %}
    first_latent = vae_to_dit_latents(vae, vae_encode(vae, first_frame_pixels, rng = encode_rng{{vae_run_options}}))
    video_first = tensor::replace_slice(video_base, first_latent, axis = 2, start = 0)
    mask_first = tensor::index_fill(video_mask, axis = 2, indices = [0], value = 1 - strength)
{% else %}
    video_first = video_base
    mask_first = video_mask
{% endif %}
{% if flags.last %}
    last_latent = vae_to_dit_latents(vae, vae_encode(vae, last_frame_pixels, rng = encode_rng{{vae_run_options}}))
    tail_mask = tensor::full([video_shape[0], video_shape[1], tensor::shape(last_latent)[2], 1, 1], 1 - strength)
    video_conditioned = tensor::concat([video_first, last_latent], axis = 2)
    mask_conditioned = tensor::concat([mask_first, tail_mask], axis = 2)
    positions = ltx::video_positions(video_first, keyframe_latent_frames = tensor::shape(last_latent)[2], keyframe_frame_index = frames - 1, keyframe_pixel_frames = 1, fps = fps)
{% else %}
    video_conditioned = video_first
    mask_conditioned = mask_first
{% endif %}
{% endif %}
{% if flags.decode_audio %}
    audio_vae = load_audio_vae(audio_vae_path{{audio_vae_options}})
    audio_shape = audio_latent_shape(audio_vae, frames = frames, fps = fps)
{% else %}
    audio_shape = empty_audio_shape
{% endif %}
{% if flags.conditioned %}
    base = pack_av(video_conditioned, tensor::zeros(audio_shape), audio_scale = audio_scale)
    packed_shape = tensor::shape(base)
    full_video_mask = tensor::broadcast_to(mask_conditioned, tensor::shape(video_conditioned))
    packed_mask = tensor::concat([full_video_mask, tensor::full([packed_shape[0], packed_shape[1], packed_shape[2], packed_shape[3] - video_shape[3], 1], 1)], axis = 3)
{% else %}
    base = pack_av(video_base, tensor::zeros(audio_shape), audio_scale = audio_scale)
{% endif %}
    positive_text = encode_prompt(text, prompt, width = width, height = height{{prompt_options}})
{% if flags.encode_negative %}
    negative_text = encode_prompt(text, negative_prompt, width = width, height = height{{negative_prompt_options}})
{% else %}
    negative_text = positive_text
{% endif %}
{% if flags.vision %}
    positive = {crossattn = positive_text.crossattn, vector = vision_condition}
    negative = {crossattn = negative_text.crossattn, vector = vision_condition}
{% else %}
    positive = positive_text
    negative = negative_text
{% endif %}
    pos = predictor(model, positive{{predictor_options}})
    neg = predictor(model, negative{{negative_predictor_options}})
    guided = {{guidance_function}}(pos, neg, scale = cfg_scale{{guidance_options}})
{% if flags.custom_sigmas %}
    sigmas = tensor::vector(custom_sigmas, dtype = "f32")
{% else %}
    sigmas = make_sigmas(guided, latent = base, steps = steps, scheduler = scheduler{{schedule_options}})
{% endif %}
    rng = encode_rng
{% if flags.shared_rng %}
    sampler_rng = rng
{% else %}
    sampler_rng = make_rng(sampler_rng_type, seed = seed)
{% endif %}
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = guided, method = method, rng = sampler_rng, eta = eta{{sample_options}})
{% if flags.hires %}
{% include "video_hires" %}
{% endif %}
    video_latent = {{result_latent}}[:, :, :{{output_video_frames}}, :tensor::shape(video_base)[3]]
    output_frames = vae_decode(vae, dit_to_vae_latents(vae, video_latent){{vae_run_options}})
{% if flags.decode_audio %}
    sound_latent = unpack_audio({{result_latent}}, channels = tensor::shape(video_base)[3], audio_shape = {{output_audio_shape}}, audio_scale = audio_scale)
    audio = audio_vae_decode(audio_vae, sound_latent)
{% else %}
    audio = {}
{% endif %}
    return {video = {frames = output_frames, fps_num = fps, fps_den = 1}, latent = {{result_latent}}, audio = audio}
}
)SD_DGL"},
{"video_reference", R"SD_DGL({% if encode_audio %}
    {{name}} = audio_vae_encode(audio_vae, {{name}}_samples, sample_rate = {{sample_rate}})
{% else %}
{% if resize_video %}
    {{source}}_pixels = image::to_f32(tensor::interpolate(tensor::index_select({{source}}, axis = 3, indices = {{indices}}), size = [{{width}}, {{height}}], axes = [1, 2]), channels = 3)
{% elif resize_image %}
    {{source}}_pixels = image::to_f32(tensor::interpolate({{source}}, size = [{{width}}, {{height}}], axes = [1, 2]), channels = 3)
{% endif %}
    {{name}}_raw = vae_to_dit_latents(vae, vae_encode(vae, {{pixels}}, rng = encode_rng{{vae_run_options}}))
    {{name}} = h3_reference_noise({{name}}_raw, seed)
{% endif %}
)SD_DGL"},
{"video_wan", R"SD_DGL(# version: 0.0.0

var {
{{variables}}
}

{% include "video_helpers" %}

fn main({{inputs}}) {
    base_model = load_dit(model_path{{model_options}})
    base_text = load_text_encoder(text_path{{text_options}})
    vae = {{vae_loader}}(vae_path{{vae_options}})
{{loras}}
    model = {{patched_model}}
    text = {{patched_text}}
    encode_rng = make_rng(rng_type, seed = seed)
    video_base = tensor::zeros(latent_shape(vae, width = width, height = height, frames = frames))
{% if flags.first %}
    first_frame_pixels = tensor::unsqueeze(image::to_f32(fit_canvas(first_frame, width, height, mode = "nearest"), channels = 3), axis = 2)
{% endif %}
{% if flags.last %}
    last_frame_pixels = tensor::unsqueeze(image::to_f32(fit_canvas(last_frame, width, height, mode = "nearest"), channels = 3), axis = 2)
{% endif %}
{% if flags.vace %}
    control_blank = tensor::full([width, height, frames, 3, 1], 0.5)
{% if flags.controls %}
    control_indices = tensor::to_list(tensor::arange(0, control_count))
    control_parts = map(control_indices, process = control_frame_pixels, args = {frames = control_video, width = width, height = height})
    control_short = tensor::concat(control_parts, axis = 2)
    control_pixels = tensor::pad(control_short, [0, 0, 0, 0, 0, frames - tensor::shape(control_short)[2]], value = 0.5)
{% else %}
    control_pixels = control_blank
{% endif %}
    inactive = vae_to_dit_latents(vae, vae_encode(vae, control_blank, rng = encode_rng{{vae_run_options}}))
    reactive = vae_to_dit_latents(vae, vae_encode(vae, control_pixels, rng = encode_rng{{vae_run_options}}))
    vace_shape = tensor::shape(inactive)
    vace_channels = math::floor(width / vace_shape[0]) * math::floor(height / vace_shape[1])
    vace_mask = tensor::full([vace_shape[0], vace_shape[1], vace_shape[2], vace_channels, 1], 1)
    vace_video = tensor::concat([inactive, reactive], axis = 3)
{% if flags.first %}
    vace_reference = vae_to_dit_latents(vae, vae_encode(vae, first_frame_pixels, rng = encode_rng{{vae_run_options}}))
    reference_context = tensor::concat([vace_reference, tensor::zeros_like(vace_reference)], axis = 3)
    vace_pixels = tensor::concat([reference_context, vace_video], axis = 2)
    vace_masks = tensor::pad(vace_mask, [0, 0, 0, 0, 1, 0])
    base = tensor::pad(video_base, [0, 0, 0, 0, 1, 0])
{% else %}
    vace_pixels = vace_video
    vace_masks = vace_mask
    base = video_base
{% endif %}
    vace_context = tensor::concat([vace_pixels, vace_masks], axis = 3)
{% elif flags.image_condition %}
    condition_blank = tensor::full([width, height, frames, 3, 1], 0.5)
{% if flags.first %}
    condition_first = tensor::replace_slice(condition_blank, first_frame_pixels, axis = 2, start = 0)
{% else %}
    condition_first = condition_blank
{% endif %}
{% if flags.last %}
    condition_pixels = tensor::replace_slice(condition_first, last_frame_pixels, axis = 2, start = frames - 1)
{% else %}
    condition_pixels = condition_first
{% endif %}
    condition_latent = vae_to_dit_latents(vae, vae_encode(vae, condition_pixels, rng = encode_rng{{vae_run_options}}))
    condition_shape = tensor::shape(condition_latent)
    mask_blank = tensor::zeros([condition_shape[0], condition_shape[1], condition_shape[2], 4, 1])
{% if flags.first %}
    first_mask = tensor::index_fill(mask_blank, axis = 2, indices = [0], value = 1)
{% else %}
    first_mask = mask_blank
{% endif %}
{% if flags.last %}
    last_mask = tensor::index_fill(first_mask[:, :, :, 3:4], axis = 2, indices = [condition_shape[2] - 1], value = 1)
    image_mask = tensor::replace_slice(first_mask, last_mask, axis = 3, start = 3)
{% else %}
    image_mask = first_mask
{% endif %}
    video_concat = tensor::concat([image_mask, condition_latent], axis = 3)
    base = video_base
{% elif flags.frozen %}
    video_shape = tensor::shape(video_base)
    mask_blank = tensor::full([video_shape[0], video_shape[1], video_shape[2], 1, 1], 1)
{% if flags.first %}
    first_latent = vae_to_dit_latents(vae, vae_encode(vae, first_frame_pixels, rng = encode_rng{{vae_run_options}}))
    base_first = tensor::replace_slice(video_base, first_latent, axis = 2, start = 0)
    mask_first = tensor::index_fill(mask_blank, axis = 2, indices = [0], value = 0)
{% else %}
    base_first = video_base
    mask_first = mask_blank
{% endif %}
{% if flags.last %}
    last_latent = vae_to_dit_latents(vae, vae_encode(vae, last_frame_pixels, rng = encode_rng{{vae_run_options}}))
    base = tensor::replace_slice(base_first, last_latent, axis = 2, start = video_shape[2] - 1)
    video_mask = tensor::index_fill(mask_first, axis = 2, indices = [video_shape[2] - 1], value = 0)
{% else %}
    base = base_first
    video_mask = mask_first
{% endif %}
{% else %}
    base = video_base
{% endif %}
{% if flags.s2v_reference %}
    reference_video = vae_to_dit_latents(vae, vae_encode(vae, first_frame_pixels, rng = encode_rng{{vae_run_options}}))
    reference_shape = tensor::shape(reference_video)
    reference_latent = tensor::reshape(reference_video, reference_shape[:4])
{% endif %}
{% if flags.driving_audio %}
    audio_encoder = load_audio_encoder(audio_encoder_path{{audio_encoder_options}})
    speech = encode_audio(audio_encoder, driving_audio, sample_rate = sample_rate)
    audio_embedding = wan::s2v_audio_window(speech, latent_frames = tensor::shape(video_base)[2])
{% endif %}
{% if flags.hunyuan %}
    concat_shape = tensor::shape(video_base)
    concat_blank = tensor::zeros_like(video_base)
    mask_blank = tensor::zeros([concat_shape[0], concat_shape[1], concat_shape[2], 1, 1])
{% if flags.first %}
    first_latent = vae_to_dit_latents(vae, vae_encode(vae, first_frame_pixels, rng = encode_rng{{vae_run_options}}))
    concat_first = tensor::replace_slice(concat_blank, first_latent[:, :, :1], axis = 2, start = 0)
    mask_first = tensor::index_fill(mask_blank, axis = 2, indices = [0], value = 1)
{% else %}
    concat_first = concat_blank
    mask_first = mask_blank
{% endif %}
{% if flags.last %}
    last_latent = vae_to_dit_latents(vae, vae_encode(vae, last_frame_pixels, rng = encode_rng{{vae_run_options}}))
    concat_latent = tensor::replace_slice(concat_first, last_latent[:, :, :1], axis = 2, start = concat_shape[2] - 1)
    concat_mask = tensor::index_fill(mask_first, axis = 2, indices = [concat_shape[2] - 1], value = 1)
{% else %}
    concat_latent = concat_first
    concat_mask = mask_first
{% endif %}
    video_concat = tensor::concat([concat_latent, concat_mask], axis = 3)
{% endif %}
{% if flags.vision %}
    vision = load_vision_encoder(vision_path{{vision_options}})
{% if flags.first %}
    vision_first = encode_vision(vision, image::to_u8(first_frame_pixels[:, :, 0]))
{% else %}
    vision_first = encode_vision(vision, image::to_u8(tensor::full([width, height, 3, 1], 0.5)), zero_input = true)
{% endif %}
{% if flags.end_vision %}
{% if flags.last %}
    vision_end = encode_vision(vision, image::to_u8(last_frame_pixels[:, :, 0]))
{% else %}
    vision_end = encode_vision(vision, image::to_u8(tensor::full([width, height, 3, 1], 0.5)), zero_input = true)
{% endif %}
    vision_condition = tensor::concat([vision_first, vision_end], axis = 1)
{% else %}
    vision_condition = vision_first
{% endif %}
{% endif %}
{% if flags.dual %}
    high_base = load_dit(high_model_path{{model_options}})
{{high_loras}}
{% endif %}
    positive_text = encode_prompt(text, prompt, width = width, height = height{{prompt_options}})
{% if flags.encode_negative %}
    negative_text = encode_prompt(text, negative_prompt, width = width, height = height{{negative_prompt_options}})
{% else %}
    negative_text = positive_text
{% endif %}
{% if flags.vision %}
    positive = {crossattn = positive_text.crossattn, vector = vision_condition}
    negative = {crossattn = negative_text.crossattn, vector = vision_condition}
{% else %}
    positive = positive_text
    negative = negative_text
{% endif %}
    pos = predictor(model, positive{{predictor_options}})
    neg = predictor(model, negative{{negative_predictor_options}})
    guided = {{guidance_function}}(pos, neg, scale = cfg_scale{{guidance_options}})
{% if flags.dual %}
    high_pos = predictor({{high_model}}, positive{{predictor_options}})
    high_neg = predictor({{high_model}}, negative{{negative_predictor_options}})
    high_guided = {{guidance_function}}(high_pos, high_neg, scale = cfg_scale{{guidance_options}})
{% endif %}
{% if flags.custom_sigmas %}
    sigmas = tensor::vector(custom_sigmas, dtype = "f32")
{% else %}
    sigmas = make_sigmas(guided, latent = base, steps = steps, scheduler = scheduler{{schedule_options}})
{% endif %}
    rng = encode_rng
{% if flags.shared_rng %}
    sampler_rng = rng
{% else %}
    sampler_rng = make_rng(sampler_rng_type, seed = seed)
{% endif %}
    start = add_noise(guided, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
{% if flags.dual %}
{% if flags.fixed_high_steps %}
    split = math::min(high_noise_steps, tensor::numel(sigmas) - 1)
{% else %}
    split = math::min(tensor::count_nonzero(tensor::threshold(sigmas, threshold = moe_boundary)), tensor::numel(sigmas) - 1)
{% endif %}
    handoff = sample(start, sigmas[:split + 1], predict = high_guided, method = method, rng = sampler_rng, eta = eta{{sample_options}})
    latent = sample(handoff, sigmas[split:], predict = guided, method = method, rng = sampler_rng, eta = eta{{sample_options}})
{% else %}
    latent = sample(start, sigmas, predict = guided, method = method, rng = sampler_rng, eta = eta{{sample_options}})
{% endif %}
{% if flags.vace_reference %}
    output_frames = vae_decode(vae, dit_to_vae_latents(vae, latent[:, :, 1:]){{vae_run_options}})
{% else %}
    output_frames = vae_decode(vae, dit_to_vae_latents(vae, latent){{vae_run_options}})
{% endif %}
    return {video = {frames = output_frames, fps_num = fps, fps_den = 1}, latent = latent, audio = {{audio}}}
}
)SD_DGL"},
};
}
#endif
