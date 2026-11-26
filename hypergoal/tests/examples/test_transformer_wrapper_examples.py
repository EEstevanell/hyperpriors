from __future__ import annotations

from hypergoal.examples.registry import get_example_spec, list_example_specs


def test_transformer_wrapper_examples_are_registered() -> None:
    names = {spec.name for spec in list_example_specs()}

    assert "cnn_dailymail_experiment_finetune" in names
    assert "e2e_nlg_experiment_finetune" in names
    assert "xsum_experiment_no_hyperpriors" in names
    assert "xsum_experiment_hyperpriors_heuristic" in names
    assert "xsum_experiment_hyperpriors_llm" in names
    assert "xsum_experiment_hyperpriors_hierarchical" in names
    assert "squad_v2_experiment_no_hyperpriors" in names
    assert "squad_v2_experiment_hyperpriors_heuristic" in names
    assert "squad_v2_experiment_hyperpriors_llm" in names
    assert "squad_v2_experiment_hyperpriors_hierarchical" in names
    assert "imdb_encoder_finetune_experiment_no_hyperpriors" in names
    assert "sst2_encoder_finetune_experiment_hyperpriors_heuristic" in names
    assert "ag_news_encoder_finetune_experiment_hyperpriors_llm" in names
    assert "liar_encoder_finetune_experiment_hyperpriors_hierarchical" in names
    assert "movie_reviews_search_transformer_embeddings" in names
    assert "movie_reviews_finetune_encoder_classifier" in names
    assert "movie_reviews_zero_shot_decoder_generation" in names
    assert "movie_reviews_zero_shot_encoder_decoder_generation" in names
    assert "xsum_experiment_finetune" not in names
    assert "squad_v2_experiment_finetune" not in names


def test_transformer_wrapper_examples_advertise_expected_requirements() -> None:
    cnn_dailymail = get_example_spec("cnn_dailymail_experiment_finetune")
    imdb_encoder_llm = get_example_spec(
        "imdb_encoder_finetune_experiment_hyperpriors_llm"
    )
    liar_encoder_no_hp = get_example_spec(
        "liar_encoder_finetune_experiment_no_hyperpriors"
    )
    xsum_llm = get_example_spec("xsum_experiment_hyperpriors_llm")
    squad_no_hp = get_example_spec("squad_v2_experiment_no_hyperpriors")
    squad_hierarchical = get_example_spec(
        "squad_v2_experiment_hyperpriors_hierarchical"
    )
    embeddings = get_example_spec("movie_reviews_search_transformer_embeddings")
    encoder_classifier = get_example_spec("movie_reviews_finetune_encoder_classifier")
    decoder = get_example_spec("movie_reviews_zero_shot_decoder_generation")
    encoder_decoder = get_example_spec(
        "movie_reviews_zero_shot_encoder_decoder_generation"
    )

    assert "hypergoal_transformers" in cnn_dailymail.requires
    assert "datasets" in cnn_dailymail.requires
    assert "datasets" in imdb_encoder_llm.requires
    assert "openai" in imdb_encoder_llm.requires
    assert liar_encoder_no_hp.requires == ("hypergoal_transformers",)
    assert "openai" in xsum_llm.requires
    assert "datasets" in xsum_llm.requires
    assert "hypergoal_transformers" in squad_no_hp.requires
    assert "datasets" in squad_no_hp.requires
    assert "openai" in squad_hierarchical.requires
    assert "jsonschema" in squad_hierarchical.requires
    assert "hypergoal_transformers" in embeddings.requires
    assert "hypergoal_sklearn" in embeddings.requires
    assert "hypergoal_transformers" in encoder_classifier.requires
    assert "hypergoal_transformers" in decoder.requires
    assert "hypergoal_transformers" in encoder_decoder.requires
