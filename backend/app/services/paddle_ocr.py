
from statistics import mean
from time import perf_counter

import numpy as np

from paddleocr import PaddleOCR

from app.core.normalization import normalize_province

from app.schemas.ocr import (
    OCRTextRegion,
    OCRResult
)


class PaddleOCRService:

    def __init__(
        self,
        device: str = "cpu",
        plate_region_end: float = 0.60,
        province_region_end: float = 0.83
    ):

        if not (
            0 < plate_region_end
            < province_region_end <= 1
        ):
            raise ValueError(
                "Invalid region boundaries"
            )

        self.device = device

        self.plate_region_end = plate_region_end
        self.province_region_end = province_region_end

        self.model = PaddleOCR(
            lang="th",
            ocr_version="PP-OCRv5",
            device=self.device,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False
        )

    def _extract_regions(
        self,
        results: list,
        image_height: int
    ) -> list[OCRTextRegion]:

        regions = []

        for result in results:

            data = result.json["res"]

            texts = data["rec_texts"]
            scores = data["rec_scores"]
            polygons = data["rec_polys"]

            for text, score, polygon in zip(
                texts,
                scores,
                polygons
            ):

                points = np.asarray(
                    polygon,
                    dtype=float
                )

                if (
                    points.ndim != 2
                    or points.shape[1] != 2
                    or points.shape[0] == 0
                ):
                    continue

                center_x = float(
                    np.mean(points[:, 0])
                )

                center_y = float(
                    np.mean(points[:, 1])
                )

                relative_y = (
                    center_y / image_height
                )

                regions.append(
                    OCRTextRegion(
                        text=text,
                        confidence=float(score),
                        polygon=points.tolist(),
                        center_x=center_x,
                        center_y=center_y,
                        relative_y=relative_y
                    )
                )

        return regions

    def _classify_regions(
        self,
        regions: list[OCRTextRegion]
    ) -> tuple[
        list[OCRTextRegion],
        list[OCRTextRegion],
        list[OCRTextRegion]
    ]:

        plate_regions = []
        province_regions = []
        ignored_regions = []

        for region in regions:

            if (
                region.relative_y
                < self.plate_region_end
            ):

                plate_regions.append(region)

            elif (
                region.relative_y
                < self.province_region_end
            ):

                province_regions.append(region)

            else:

                ignored_regions.append(region)

        return (
            plate_regions,
            province_regions,
            ignored_regions
        )

    def _combine_regions(
        self,
        regions: list[OCRTextRegion]
    ) -> tuple[str, float]:

        if not regions:
            return "", 0.0

        ordered = sorted(
            regions,
            key=lambda region: region.center_x
        )

        text = "".join(
            region.text
            for region in ordered
        )

        text = normalize_province(text)

        confidence = mean(
            region.confidence
            for region in ordered
        )

        return text, confidence

    def recognize(
        self,
        image: np.ndarray
    ) -> OCRResult:

        if (
            not isinstance(image, np.ndarray)
            or image.size == 0
            or image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
        ):
            raise ValueError(
                "Expected a non-empty uint8 BGR image"
            )

        processing_start = perf_counter()

        image_height = image.shape[0]

        inference_start = perf_counter()

        results = list(
            self.model.predict(
                input=image
            )
        )

        inference_ms = (
            perf_counter() - inference_start
        ) * 1000

        regions = self._extract_regions(
            results,
            image_height
        )

        (
            plate_regions,
            province_regions,
            ignored_regions
        ) = self._classify_regions(regions)

        plate, plate_confidence = (
            self._combine_regions(
                plate_regions
            )
        )

        province, province_confidence = (
            self._combine_regions(
                province_regions
            )
        )

        processing_ms = (
            perf_counter() - processing_start
        ) * 1000

        return OCRResult(
            plate=plate,
            province=province,

            plate_confidence=plate_confidence,
            province_confidence=province_confidence,

            regions=regions,
            plate_regions=plate_regions,
            province_regions=province_regions,
            ignored_regions=ignored_regions,

            inference_ms=inference_ms,
            processing_ms=processing_ms
        )
