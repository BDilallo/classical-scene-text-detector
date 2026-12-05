from textdet.pipeline import (s1_prepare, s2_enhance, s3_edges, s4_candidates, s4b_thin,
                              s5_characters, s6_grouping, s7_words, s7b_extend, s7c_split,
                              s8_polygons, s9_merge, s9b_short, s9c_standalone)

# Classical pipeline, calls stages s1-s9 in order.
# s1 once per image, s2-s3 per pyramid level, s4-s8 per polarity, s9 once per image.
class TextDetector:
    def __init__(self, cfg):
        self.cfg = cfg

    # Detect text in a BGR image; returns polygons in original image coordinates.
    def detect(self, img, debug=None):
        cfg = self.cfg
        levels, hues, lights, scale = s1_prepare.prepare(img, cfg["preprocess"],
                                                         cfg["multiscale"], debug)

        detections, small = [], []
        for level, (gray, hue, light) in enumerate(zip(levels, hues, lights)):
            lt = f"_L{level}"
            enhanced = s2_enhance.enhance(gray, cfg["preprocess"], debug, lt)
            edges = s3_edges.edges(enhanced, cfg["candidates"], debug, lt)

            for polarity in cfg["candidates"]["polarities"]:
                pt = f"_{polarity}{lt}"
                mask = s4_candidates.candidates(enhanced, edges, polarity, cfg["candidates"],
                                                debug, pt)
                chars = s5_characters.characters(mask, edges, cfg["components"], debug, pt)
                groups = s6_grouping.group(chars, hue, cfg["grouping"], debug, pt)
                words = s7_words.words(groups, cfg["words"])
                words = s7b_extend.extend(words, light, cfg["extend"])
                words = s7c_split.split(words, light, cfg["split"])
                for poly, info in s8_polygons.polygons(words, cfg["geometry"]):
                    detections.append((poly, info, level, pt))

                if level == 0 and cfg["thin_pass"]["enabled"]:
                    small += self.small_text(enhanced, edges, hue, light, polarity,
                                             cfg["thin_pass"], debug, f"_thin{pt}")

        extra = self.upscaled_text(img, debug) if cfg["upscaled_pass"]["enabled"] else []
        boxes = s9_merge.collect(detections + small, extra, scale)
        boxes = s9b_short.drop_doubtful(boxes, cfg)
        boxes = s9_merge.merge(boxes, cfg["multiscale"])
        boxes = s9c_standalone.drop_standalone(boxes, cfg["standalone"])
        return [b["poly"] for b in boxes]

    # Small text on an enlarged image, with lighter smoothing; polygons in level-0 pixels.
    def upscaled_text(self, img, debug=None):
        cfg, t = self.cfg, self.cfg["upscaled_pass"]
        big, _ = s1_prepare.resize_long_side(img, round(cfg["preprocess"]["long_side"]
                                                        * t["scale"]))
        enhanced = s2_enhance.enhance(s1_prepare.to_gray(big),
                                      {**cfg["preprocess"], "bilateral": t["bilateral"]},
                                      debug, "_up")
        edges = s3_edges.edges(enhanced, cfg["candidates"], debug, "_up")
        hue, light = s1_prepare.to_hue(big), s1_prepare.to_lightness(big)
        found = []
        for polarity in cfg["candidates"]["polarities"]:
            found += self.small_text(enhanced, edges, hue, light, polarity, t, debug,
                                     f"_up_{polarity}")
        return [(poly / t["scale"], {**info, "h": info["h"] / t["scale"]}, 0, source)
                for poly, info, _, source in found]

    # Extra pass for small text: stage 4b, then stages 5-8 with stricter rules.
    def small_text(self, enhanced, edges, hue, light, polarity, t, debug, tag):
        mask = s4b_thin.candidates(enhanced, edges, polarity, self.cfg, t, debug, tag)
        cfg = s4b_thin.strict_config(self.cfg, t, mask.shape[0])
        chars = s5_characters.characters(mask, edges, cfg["components"], debug, tag)
        groups = s6_grouping.group(chars, hue, cfg["grouping"], debug, tag,
                                   min_chars=cfg["words"]["min_chars"])
        words = s4b_thin.small_words(s7_words.words(groups, cfg["words"]), t)
        words = s7b_extend.extend(words, light, cfg["extend"])
        words = s7c_split.split(words, light, cfg["split"])
        return [(poly, info, 0, tag)
                for poly, info in s8_polygons.polygons(words, cfg["geometry"])]
