use thiserror::Error;

#[derive(Debug, Error)]
pub enum VisionError {
    #[error("invalid parameters: {0}")]
    InvalidParams(String),

    #[error("image error: {0}")]
    Image(#[from] image::ImageError),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("ocr engine unavailable: {0}")]
    Unavailable(String),

    #[error("ocr execution failed: {0}")]
    Execution(String),

    #[error("screenshot budget exceeded: {0}")]
    BudgetExceeded(String),
}

pub type VisionResult<T> = Result<T, VisionError>;
