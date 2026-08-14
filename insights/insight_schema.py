from pydantic import BaseModel, ConfigDict, Field


class InsightReport(BaseModel):
    model_config = ConfigDict(extra="ignore")

    executive_summary: list[str] = Field(default_factory=list)
    key_findings: list[str] = Field(default_factory=list)
    data_quality_notes: list[str] = Field(default_factory=list)
    visualization_explanations: list[str] = Field(default_factory=list)
    ml_findings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    recommended_next_questions: list[str] = Field(default_factory=list)
