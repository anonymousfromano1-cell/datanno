from pydantic import BaseModel


class TupleAnnotationResult(BaseModel):
    # Each annotation: [holder_term, [holder_tags], aspect_term, [aspect_tags],
    #                   sentiment_term, [sentiment_tags], polarity]
    annotations: list[list]


schema = TupleAnnotationResult.model_json_schema()
