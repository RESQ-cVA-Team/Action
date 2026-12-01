import unittest

from src.planners.langchain.request_orchestrator import _metric_from_option_words, _validate_option_words_name_one_metric


class OptionWordsTests(unittest.TestCase):
    def test_options_of_one_metric_name_that_metric(self) -> None:
        self.assertEqual(_metric_from_option_words("How many of my patients had CT imaging?", {}, None), {"metric": "IMAGING_TYPE"})
        self.assertEqual(_metric_from_option_words("How many patients received alteplase?", {}, None), {"metric": "THROMBOLYSIS_DRUGS"})

    def test_a_metric_name_wins_over_the_option_names_in_it(self) -> None:
        # "stroke mimics" is a STROKE_TYPE option; "craniectomy" also an ICH and SAH treatment type.
        self.assertEqual(_metric_from_option_words("Show me stroke mimics diagnosis as a bar chart", {"chart_type": "BAR"}, None), {"chart_type": "BAR", "metric": "STROKE_MIMICS_DIAGNOSIS"})
        self.assertEqual(_metric_from_option_words("How many patients had a craniectomy?", {}, None), {"metric": "CRANIECTOMY"})
        self.assertIsNone(_validate_option_words_name_one_metric("How many patients had a craniectomy?", {}, None))

    def test_the_counted_option_is_not_also_a_filter(self) -> None:
        share = _metric_from_option_words("Make a line chart of percentage of ischemic strokes per quarter", {"chart_type": "LINE", "stroke_type": "ISCHEMIC"}, None)
        self.assertEqual(share, {"chart_type": "LINE", "metric": "STROKE_TYPE"})
        self.assertEqual(_metric_from_option_words("Percentage of female patients", {"sex": "FEMALE"}, None), {"metric": "SEX"})

    def test_a_named_metric_is_kept(self) -> None:
        entities = {"metric": "DTN", "stroke_type": "ISCHEMIC"}
        self.assertEqual(_metric_from_option_words("DTN for ischemic strokes", entities, None), entities)

    def test_an_option_filter_on_a_previous_plan_stays_a_filter(self) -> None:
        on_plan = 'Previous chart plan (carry over everything except what the user explicitly changes):\n{"charts": [{"metrics": [{"metric": "DTN"}]}]}\n\nUser\'s newest instruction:\n'
        for text, entities in [("for ischemic patients", {"stroke_type": "ISCHEMIC"}), ("and for female patients?", {"sex": "FEMALE"})]:
            self.assertEqual(_metric_from_option_words(on_plan + text, entities, None), entities, text)
        # Without the previous plan the same words name the metric.
        self.assertEqual(_metric_from_option_words("How many ischemic strokes did we have?", {"stroke_type": "ISCHEMIC"}, None), {"metric": "STROKE_TYPE"})
        # An option no filter reads is still the metric on top of a previous plan.
        self.assertEqual(_metric_from_option_words(on_plan + "What percentage of my patients had a CT scan?", {}, None), {"metric": "IMAGING_TYPE"})

    def test_on_a_plan_of_the_options_metric_the_option_names_it_again(self) -> None:
        on_sex = 'Previous chart plan (carry over everything except what the user explicitly changes):\n{"values": [{"metric": "SEX", "categories": ["female"]}]}\n\nUser\'s newest instruction:\n'
        self.assertEqual(_metric_from_option_words(on_sex + "and male patients?", {"sex": "MALE"}, None), {"metric": "SEX"})
        on_type = 'Previous chart plan (carry over everything except what the user explicitly changes):\n{"charts": [{"metrics": [{"metric": "STROKE_TYPE", "categories": ["intracerebral_hemorrhage"]}]}]}\n\nUser\'s newest instruction:\n'
        self.assertEqual(_metric_from_option_words(on_type + "now ischemic strokes", {"stroke_type": "ISCHEMIC"}, None), {"metric": "STROKE_TYPE"})

    def test_two_option_filters_on_a_previous_plan_ask_nothing(self) -> None:
        on_plan = 'Previous chart plan (carry over everything except what the user explicitly changes):\n{"charts": [{"metrics": [{"metric": "DTN"}]}]}\n\nUser\'s newest instruction:\n'
        entities = {"sex": "FEMALE", "stroke_type": "ISCHEMIC"}
        self.assertEqual(_metric_from_option_words(on_plan + "for female ischemic patients", entities, None), entities)
        self.assertIsNone(_validate_option_words_name_one_metric(on_plan + "for female ischemic patients", entities, None))

    def test_only_the_users_words_are_read(self) -> None:
        edit = 'Previous chart plan (carry over everything except what the user explicitly changes):\n{"categories": ["ct"]}\n\nUser\'s newest instruction:\nShow it per quarter'
        self.assertEqual(_metric_from_option_words(edit, {}, None), {})
        exchange = "Show me patients\nThe assistant asked: Did you mean CT imaging?\nThe user answered: no"
        self.assertEqual(_metric_from_option_words(exchange, {}, None), {})

    def test_names_are_read_in_english_and_the_users_language(self) -> None:
        # Czech "ambulance" is an outpatient clinic: only a Czech request reads it as one.
        self.assertEqual(_metric_from_option_words("How many patients arrived by ambulance?", {}, None), {"metric": "ARRIVAL_MODE"})
        clarification = _validate_option_words_name_one_metric("How many patients arrived by ambulance?", {}, "cs")
        assert clarification is not None
        self.assertEqual(clarification.clarification_options, ["ARRIVAL_MODE", "FIRST_CONTACT_PLACE"])
        self.assertEqual(_metric_from_option_words("Kolik pacientů mělo ischemický iktus?", {}, "cs"), {"metric": "STROKE_TYPE"})

    def test_options_of_several_metrics_ask_which_metric(self) -> None:
        question = "How many patients came from another hospital?"
        self.assertEqual(_metric_from_option_words(question, {}, None), {})
        outcome = _validate_option_words_name_one_metric(question, {}, None)
        assert outcome is not None
        self.assertEqual((outcome.decision, outcome.clarification_type), ("clarify", "metric"))
        self.assertEqual(outcome.clarification_options, ["ARRIVAL_MODE", "DISCHARGE_DESTINATION"])
        self.assertIsNone(_validate_option_words_name_one_metric(question, {"metric": "ARRIVAL_MODE"}, None))


    def test_a_grouping_is_not_what_is_counted(self) -> None:
        self.assertEqual(_metric_from_option_words("Show CT imaging by age", {"group_by": "AGE"}, None), {"group_by": "AGE", "metric": "IMAGING_TYPE"})
        split = _metric_from_option_words("How many patients arrived by ambulance, split by sex?", {"group_by": "SEX_TYPE"}, None)
        self.assertEqual(split, {"group_by": "SEX_TYPE", "metric": "ARRIVAL_MODE"})
        self.assertEqual(_metric_from_option_words("Show age by sex", {"group_by": "SEX_TYPE"}, None), {"group_by": "SEX_TYPE", "metric": "AGE"})

    def test_a_sex_or_stroke_type_beside_another_metric_is_a_filter(self) -> None:
        for question, entities, metric in (
            ("How many women had CT imaging in 2025?", {"sex": "FEMALE"}, "IMAGING_TYPE"),
            ("How many female patients arrived by ambulance?", {"sex": "FEMALE"}, "ARRIVAL_MODE"),
        ):
            self.assertEqual(_metric_from_option_words(question, entities, None), {**entities, "metric": metric}, question)
            self.assertIsNone(_validate_option_words_name_one_metric(question, entities, None), question)

    def test_two_filters_alone_leave_the_metric_to_the_model(self) -> None:
        question = "Make a line chart of percentage of ischemic strokes in female patients per quarter"
        entities = {"chart_type": "LINE", "stroke_type": "ISCHEMIC", "sex": "FEMALE", "group_by": "QUARTER"}
        self.assertEqual(_metric_from_option_words(question, entities, None), entities)
        self.assertIsNone(_validate_option_words_name_one_metric(question, entities, None))

    def test_an_option_generic_in_english_is_generic_in_every_language(self) -> None:
        for question, language in (("Kolik pacientů přijelo z jiné nemocnice?", "cs"), ("Kolik pacientů: ne", "cs"), ("Πόσοι ασθενείς ήρθαν από άλλο νοσοκομείο;", "el")):
            self.assertIsNone(_validate_option_words_name_one_metric(question, {}, language), question)

if __name__ == "__main__":
    unittest.main()
